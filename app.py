import os
import io
import csv
from flask import Flask, request, jsonify, render_template, make_response
from flask_cors import CORS

import dataset_manager
import model_manager

app = Flask(__name__, 
            static_folder="static", 
            template_folder="templates")
CORS(app)

# Ensure folders exist
os.makedirs("templates", exist_ok=True)
os.makedirs("static/css", exist_ok=True)
os.makedirs("static/js", exist_ok=True)

# Path to dataset and default model
DATASET_PATH = None
DEFAULT_MODEL = "logistic_regression"

def init_application():
    """Initializes the dataset and trains all three models if not already present or if they have insufficient vocabulary."""
    global DATASET_PATH
    print("--------------------------------------------------")
    print("Initializing Sentiment Analysis System Backend...")
    
    # 1. Download or generate dataset
    DATASET_PATH = dataset_manager.get_or_download_dataset()
    
    # 2. Check and train ALL THREE models
    models_to_check = ["logistic_regression", "naive_bayes", "linear_svm"]
    
    for model_name in models_to_check:
        print(f"Checking status for model '{model_name}'...")
        payload = model_manager.load_saved_model(model_name)
        
        # Self-healing check: if not trained, or if trained with max_features < 10000, trigger retrain
        needs_training = False
        if not payload:
            print(f"-> Model '{model_name}' not found on disk.")
            needs_training = True
        else:
            vocab_size = payload.get("hyperparameters", {}).get("max_features", 0)
            if vocab_size < 10000:
                print(f"-> Model '{model_name}' has low-capacity vocabulary ({vocab_size}). Triggering self-healing retrain...")
                needs_training = True
                
        if needs_training:
            try:
                print(f"Training robust model '{model_name}' with 10,000 features...")
                model_manager.train_and_save_model(
                    dataset_path=DATASET_PATH,
                    classifier_type=model_name,
                    max_features=10000,
                    ngram_range=(1, 2),
                    train_ratio=0.8,
                    sample_size=15000
                )
                print(f"-> Model '{model_name}' trained and saved successfully!")
            except Exception as e:
                print(f"[ERROR] Failed training model '{model_name}' on startup: {e}")
        else:
            print(f"-> Model '{model_name}' loaded successfully with high-capacity vocabulary.")
            
    print("All models verified. Backend Initialized Successfully!")
    print("--------------------------------------------------")

@app.route("/")
def index():
    """Serves the main application page."""
    return render_template("index.html")

@app.route("/api/stats", methods=["GET"])
def get_stats():
    """Endpoint serving dataset analytics and vocabulary distribution statistics."""
    global DATASET_PATH
    if not DATASET_PATH:
        DATASET_PATH = dataset_manager.get_or_download_dataset()
        
    stats = dataset_manager.get_dataset_stats(DATASET_PATH)
    return jsonify(stats)

@app.route("/api/metrics", methods=["GET"])
def get_metrics():
    """Endpoint serving active metrics of a specific saved model."""
    model_type = request.args.get("model_type", DEFAULT_MODEL)
    payload = model_manager.load_saved_model(model_type)
    
    if not payload:
        return jsonify({"error": f"Model '{model_type}' is not yet trained.", "trained": False}), 200
        
    return jsonify({
        "trained": True,
        "metrics": payload["metrics"],
        "hyperparameters": payload["hyperparameters"],
        "classifier_type": payload["classifier_type"]
    })

@app.route("/api/analyze", methods=["POST"])
def analyze_text():
    """Endpoint executing real-time sentiment analysis, highlighting, and metric summaries."""
    data = request.get_json() or {}
    text = data.get("text", "").strip()
    model_type = data.get("model_type", DEFAULT_MODEL)
    
    if not text:
        return jsonify({"error": "No text provided"}), 400
        
    analysis = model_manager.analyze_sentiment_text(text, model_type)
    if "error" in analysis:
        return jsonify(analysis), 400
        
    return jsonify(analysis)

@app.route("/api/train", methods=["POST"])
def train_model():
    """Endpoint for launching dynamic training with custom hyperparameters and dataset split ratios."""
    global DATASET_PATH
    if not DATASET_PATH:
        DATASET_PATH = dataset_manager.get_or_download_dataset()
        
    data = request.get_json() or {}
    model_type = data.get("model_type", DEFAULT_MODEL)
    max_features = int(data.get("max_features", 5000))
    ngram_min = int(data.get("ngram_min", 1))
    ngram_max = int(data.get("ngram_max", 2))
    train_ratio = float(data.get("train_ratio", 0.8))
    sample_size = int(data.get("sample_size", 15000))
    
    try:
        metrics = model_manager.train_and_save_model(
            dataset_path=DATASET_PATH,
            classifier_type=model_type,
            max_features=max_features,
            ngram_range=(ngram_min, ngram_max),
            train_ratio=train_ratio,
            sample_size=sample_size
        )
        return jsonify({"success": True, "metrics": metrics})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500

@app.route("/api/export/metrics", methods=["GET"])
def export_metrics():
    """Generates and serves a downloadable CSV file of model performance metrics."""
    model_type = request.args.get("model_type", DEFAULT_MODEL)
    payload = model_manager.load_saved_model(model_type)
    
    if not payload:
        return make_response(f"Model '{model_type}' is not yet trained.", 404)
        
    metrics = payload["metrics"]
    hyperparams = payload["hyperparameters"]
    
    output = io.StringIO()
    writer = csv.writer(output)
    
    # Write CSV Content
    writer.writerow(["Sentiment Analysis System - Model Performance Metrics"])
    writer.writerow(["Model Classifier Type", payload["classifier_type"]])
    writer.writerow([])
    writer.writerow(["Hyperparameter", "Value"])
    writer.writerow(["TF-IDF Max Vocabulary Features", hyperparams.get("max_features")])
    writer.writerow(["TF-IDF N-gram Range", f"({hyperparams.get('ngram_range')[0]}, {hyperparams.get('ngram_range')[1]})"])
    writer.writerow(["Train Split Ratio", f"{hyperparams.get('train_ratio') * 100:.1f}%"])
    writer.writerow(["Subsampled Training Size", hyperparams.get("sample_size")])
    writer.writerow([])
    writer.writerow(["Evaluation Metric", "Score Percentage"])
    writer.writerow(["Accuracy", f"{metrics['accuracy'] * 100:.4f}%"])
    writer.writerow(["Precision", f"{metrics['precision'] * 100:.4f}%"])
    writer.writerow(["Recall", f"{metrics['recall'] * 100:.4f}%"])
    writer.writerow(["F1 Score", f"{metrics['f1_score'] * 100:.4f}%"])
    writer.writerow(["ROC AUC Score", f"{metrics['roc_curve']['auc']:.6f}"])
    writer.writerow([])
    writer.writerow(["Confusion Matrix Counts"])
    writer.writerow(["True Positive (TP)", metrics["confusion_matrix"]["true_positive"]])
    writer.writerow(["False Positive (FP)", metrics["confusion_matrix"]["false_positive"]])
    writer.writerow(["True Negative (TN)", metrics["confusion_matrix"]["true_negative"]])
    writer.writerow(["False Negative (FN)", metrics["confusion_matrix"]["false_negative"]])
    
    response = make_response(output.getvalue())
    response.headers["Content-Disposition"] = f"attachment; filename={model_type}_metrics.csv"
    response.headers["Content-type"] = "text/csv"
    return response

@app.route("/api/export/predictions", methods=["POST"])
def export_predictions():
    """Generates and serves a CSV log of history items submitted in the active playground session."""
    data = request.get_json() or {}
    history = data.get("history", [])
    
    output = io.StringIO()
    writer = csv.writer(output)
    
    writer.writerow(["Sentiment Playground History Logs"])
    writer.writerow(["Timestamp", "Input Review Snippet", "Model Used", "Predicted Sentiment", "Positivity Confidence", "Negativity Confidence"])
    
    for idx, item in enumerate(history):
        snippet = item.get("text", "")
        # Truncate text slightly for comfortable CSV display
        if len(snippet) > 150:
            snippet = snippet[:147] + "..."
            
        writer.writerow([
            item.get("timestamp", ""),
            snippet,
            item.get("model", ""),
            item.get("sentiment", "").upper(),
            f"{item.get('confidence_positive', 0) * 100:.2f}%",
            f"{item.get('confidence_negative', 0) * 100:.2f}%"
        ])
        
    response = make_response(output.getvalue())
    response.headers["Content-Disposition"] = "attachment; filename=sentiment_history_export.csv"
    response.headers["Content-type"] = "text/csv"
    return response

if __name__ == "__main__":
    # Boot initializer manually to trigger dataset download/generation before starting server
    init_application()
    app.run(host="0.0.0.0", port=5000, debug=True)
