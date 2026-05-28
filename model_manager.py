import os
import re
import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, roc_curve, auc

SAVED_MODELS_DIR = "saved_models"

# Standard Stopwords for NLP visualizer
STOPWORDS = {
    "i", "me", "my", "myself", "we", "our", "ours", "ourselves", "you", "your", "yours", "yourself",
    "yourselves", "he", "him", "his", "himself", "she", "her", "hers", "herself", "it", "its", "itself",
    "they", "them", "their", "theirs", "themselves", "what", "which", "who", "whom", "this", "that",
    "these", "those", "am", "is", "are", "was", "were", "be", "been", "being", "have", "has", "had",
    "having", "do", "does", "did", "doing", "a", "an", "the", "and", "but", "if", "or", "because",
    "as", "until", "while", "of", "at", "by", "for", "with", "about", "against", "between", "into",
    "through", "during", "before", "after", "above", "below", "to", "from", "up", "down", "in", "out",
    "on", "off", "over", "under", "again", "further", "then", "once", "here", "there", "when", "where",
    "why", "how", "all", "any", "both", "each", "few", "more", "most", "other", "some", "such", "no",
    "nor", "not", "only", "own", "same", "so", "than", "too", "very", "s", "t", "can", "will", "just",
    "don", "should", "now", "br", "movie", "film", "show", "one", "like", "story", "time", "well", 
    "also", "really", "would", "even", "bad", "good", "get", "see", "much", "people", "make", 
    "character", "characters", "scene", "scenes", "plot", "acting", "director", "watch", "films", 
    "movies", "shows", "think", "first", "many", "way", "could", "never", "little", "two", "man", 
    "still", "know", "say", "thing", "years", "seen", "back", "end", "something", "go", "great", "best"
}

def preprocess_pipeline_details(text):
    """
    Simulates and returns the raw output at each step of the NLP preprocessing pipeline.
    Helps the frontend display a beautiful step-by-step visual.
    """
    if not isinstance(text, str):
        text = ""
    
    # Stage 0: Raw
    stage0 = text
    
    # Stage 1: Strip HTML tags
    stage1 = re.sub(r'<[^>]+>', ' ', stage0)
    stage1 = re.sub(r'\s+', ' ', stage1).strip()
    
    # Stage 2: Lowercasing & Punctuation removal (keep letters and spaces)
    stage2 = re.sub(r'[^a-zA-Z\s]', '', stage1.lower())
    stage2 = re.sub(r'\s+', ' ', stage2).strip()
    
    # Stage 3: Tokenization (splitting into words)
    stage3 = stage2.split()
    
    # Stage 4: Stopword Filtering
    stage4 = [word for word in stage3 if word not in STOPWORDS]
    
    return {
        "raw": stage0,
        "html_cleaned": stage1,
        "lowercase_punc_removed": stage2,
        "tokenized": stage3,
        "stopwords_removed": stage4
    }

def clean_text_for_training(text):
    """Cleans a review string for model training"""
    if not isinstance(text, str):
        return ""
    # Strip HTML tags
    text = re.sub(r'<[^>]+>', ' ', text)
    # Lowercase & remove non-alphabetic characters
    text = re.sub(r'[^a-zA-Z\s]', '', text.lower())
    # Single spaces
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def train_and_save_model(dataset_path, classifier_type="logistic_regression", max_features=5000, 
                         ngram_range=(1, 2), train_ratio=0.8, sample_size=15000):
    """
    Trains a model with custom hyperparameters, evaluates performance,
    computes detailed ROC/Confusion Matrix charts data, and saves to disk via joblib.
    """
    print(f"Training started: Model={classifier_type}, MaxFeatures={max_features}, ngrams={ngram_range}, Split={train_ratio}, Subsample={sample_size}")
    
    # Create directory for models if it doesn't exist
    if not os.path.exists(SAVED_MODELS_DIR):
        os.makedirs(SAVED_MODELS_DIR)

    # Load dataset
    df = pd.read_csv(dataset_path)
    
    # If the dataset exceeds the requested training sample size, subsample randomly (maintaining class balance)
    if len(df) > sample_size:
        pos_available = df[df['sentiment'] == 'positive']
        neg_available = df[df['sentiment'] == 'negative']
        
        half_size = int(sample_size / 2)
        pos_sample_size = min(half_size, len(pos_available))
        neg_sample_size = min(half_size, len(neg_available))
        
        pos_df = pos_available.sample(pos_sample_size, random_state=42)
        neg_df = neg_available.sample(neg_sample_size, random_state=42)
        
        df = pd.concat([pos_df, neg_df]).sample(frac=1, random_state=42).reset_index(drop=True)
    
    # Clean texts
    print("Preprocessing texts...")
    df['cleaned_review'] = df['review'].apply(clean_text_for_training)
    
    X = df['cleaned_review']
    y = df['sentiment'].apply(lambda x: 1 if x == 'positive' else 0) # 1: positive, 0: negative
    
    # Train-test split
    test_size = 1.0 - train_ratio
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42, stratify=y)
    
    # Vectorizer
    vectorizer = TfidfVectorizer(max_features=max_features, ngram_range=ngram_range, stop_words='english')
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)
    
    # Classifier initialization
    if classifier_type in ["logistic_regression", "test_logistic_regression"]:
        model = LogisticRegression(C=1.0, max_iter=1000, random_state=42)
    elif classifier_type == "naive_bayes":
        model = MultinomialNB(alpha=1.0)
    elif classifier_type == "linear_svm":
        # Using SGDClassifier with log_loss so we get robust probabilities output
        model = SGDClassifier(loss="log_loss", alpha=0.0001, max_iter=1000, random_state=42)
    else:
        raise ValueError(f"Unknown classifier type: {classifier_type}")
        
    # Fit model
    print("Fitting model...")
    model.fit(X_train_vec, y_train)
    
    # Evaluate
    print("Evaluating model...")
    y_pred = model.predict(X_test_vec)
    
    # Handle probability calculation
    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(X_test_vec)[:, 1]
    else:
        # Fallback using decision function scaled with sigmoid if needed
        dec = model.decision_function(X_test_vec)
        y_prob = 1 / (1 + np.exp(-dec))
        
    accuracy = accuracy_score(y_test, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(y_test, y_pred, average='binary')
    
    # Confusion Matrix
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
    cm_data = {
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp)
    }
    
    # ROC Curve Data
    fpr, tpr, thresholds = roc_curve(y_test, y_prob)
    roc_auc = auc(fpr, tpr)
    
    # Subsample ROC data points (max 80 points) so we don't pass an excessive payload to the frontend charts
    indices = np.linspace(0, len(fpr) - 1, min(80, len(fpr)), dtype=int)
    roc_data = {
        "fpr": fpr[indices].tolist(),
        "tpr": tpr[indices].tolist(),
        "auc": float(roc_auc)
    }
    
    # Extract top positive/negative coefficients
    feature_names = vectorizer.get_feature_names_out()
    
    if classifier_type in ["logistic_regression", "linear_svm", "test_logistic_regression"]:
        coefs = model.coef_[0]
    elif classifier_type == "naive_bayes":
        # For MultinomialNB, log ratio of feature probabilities represents sentiment influence
        coefs = model.feature_log_prob_[1] - model.feature_log_prob_[0]
    else:
        coefs = np.zeros(len(feature_names))

    sorted_indices = np.argsort(coefs)
    top_negative = sorted_indices[:15]
    top_positive = sorted_indices[-15:][::-1]
    
    weights_data = {
        "positive": [{"word": feature_names[idx], "weight": float(coefs[idx])} for idx in top_positive],
        "negative": [{"word": feature_names[idx], "weight": float(coefs[idx])} for idx in top_negative]
    }
    
    metrics = {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "confusion_matrix": cm_data,
        "roc_curve": roc_data,
        "weights": weights_data,
        "train_size": len(X_train),
        "test_size": len(X_test),
        "total_vocabulary": len(feature_names)
    }
    
    # Save artifacts using joblib
    model_path = os.path.join(SAVED_MODELS_DIR, f"{classifier_type}.joblib")
    saved_payload = {
        "classifier_type": classifier_type,
        "model": model,
        "vectorizer": vectorizer,
        "metrics": metrics,
        "hyperparameters": {
            "max_features": max_features,
            "ngram_range": list(ngram_range),
            "train_ratio": train_ratio,
            "sample_size": sample_size
        }
    }
    joblib.dump(saved_payload, model_path)
    print(f"Model saved successfully to: {model_path}")
    
    return metrics

def load_saved_model(classifier_type="logistic_regression"):
    """Loads a pre-trained model payload from disk using joblib"""
    model_path = os.path.join(SAVED_MODELS_DIR, f"{classifier_type}.joblib")
    if not os.path.exists(model_path):
        return None
    try:
        return joblib.load(model_path)
    except Exception as e:
        print(f"Error loading model {classifier_type}: {e}")
        return None

def analyze_sentiment_text(text, classifier_type="logistic_regression"):
    """
    Runs sentiment classification on user input.
    Extracts token-level feature coefficients to support the color-coded word highlight feature.
    """
    payload = load_saved_model(classifier_type)
    if not payload:
        return {"error": f"Model '{classifier_type}' is not trained. Please train the model first."}
        
    model = payload["model"]
    vectorizer = payload["vectorizer"]
    
    # Stage-by-stage details for NLP pipeline explainer
    pipeline_details = preprocess_pipeline_details(text)
    
    # Clean text and vectorize
    cleaned = clean_text_for_training(text)
    if not cleaned.strip():
        return {
            "label": "neutral",
            "confidence_positive": 0.5,
            "confidence_negative": 0.5,
            "pipeline": pipeline_details,
            "word_contributions": [],
            "text_stats": {"char_count": len(text), "word_count": 0, "readability": "N/A"}
        }
        
    vec = vectorizer.transform([cleaned])
    
    # Prediction Probability
    if hasattr(model, "predict_proba"):
        prob = model.predict_proba(vec)[0]
        prob_pos = float(prob[1])
        prob_neg = float(prob[0])
    else:
        # Fallback to decision function converted to probability via sigmoid
        dec = model.decision_function(vec)[0]
        prob_pos = float(1 / (1 + np.exp(-dec)))
        prob_neg = 1.0 - prob_pos
        
    label = "positive" if prob_pos >= 0.5 else "negative"
    
    # Calculate word-level contributions (Explainable AI highlight)
    feature_names = vectorizer.get_feature_names_out()
    
    if classifier_type in ["logistic_regression", "linear_svm", "test_logistic_regression"]:
        coefs = model.coef_[0]
    elif classifier_type == "naive_bayes":
        coefs = model.feature_log_prob_[1] - model.feature_log_prob_[0]
    else:
        coefs = np.zeros(len(feature_names))
        
    # Find active features in the current text input
    feature_index_map = {word: i for i, word in enumerate(feature_names)}
    
    # Split text into original tokens to preserve case and punctuation for original text replacement
    words_original = text.split()
    
    word_contributions = []
    for raw_word in words_original:
        # Normalize the word to match vocabulary keys
        norm_word = re.sub(r'[^a-zA-Z]', '', raw_word).lower()
        
        weight = 0.0
        if norm_word in feature_index_map and norm_word not in STOPWORDS:
            idx = feature_index_map[norm_word]
            weight = float(coefs[idx])
            
        word_contributions.append({
            "original_word": raw_word,
            "normalized_word": norm_word,
            "weight": weight
        })

    # Readability Metric (Simple Flesch-Kincaid estimate)
    sentences = len(re.split(r'[.!?]+', text))
    sentences = max(1, sentences)
    words_count = len(words_original)
    
    # Simple syllable count estimate
    vowels = "aeiouy"
    syllables = 0
    for w in words_original:
        w_clean = re.sub(r'[^a-zA-Z]', '', w).lower()
        count = 0
        if len(w_clean) > 0:
            if w_clean[0] in vowels:
                count += 1
            for index in range(1, len(w_clean)):
                if w_clean[index] in vowels and w_clean[index - 1] not in vowels:
                    count += 1
            if w_clean.endswith("e"):
                count -= 1
            if count == 0:
                count = 1
            syllables += count
            
    # Flesch Readability Score formula
    if words_count > 0:
        readability_score = 206.835 - 1.015 * (words_count / sentences) - 84.6 * (syllables / words_count)
        if readability_score >= 90:
            readability_label = "Very Easy (5th Grade)"
        elif readability_score >= 80:
            readability_label = "Easy (6th Grade)"
        elif readability_score >= 70:
            readability_label = "Fairly Easy (7th Grade)"
        elif readability_score >= 60:
            readability_label = "Standard (8th-9th Grade)"
        elif readability_score >= 50:
            readability_label = "Fairly Difficult (High School)"
        elif readability_score >= 30:
            readability_label = "Difficult (College)"
        else:
            readability_label = "Very Confusing (Graduate)"
    else:
        readability_label = "N/A"
        
    text_stats = {
        "char_count": len(text),
        "word_count": words_count,
        "readability": readability_label
    }
    
    return {
        "label": label,
        "confidence_positive": prob_pos,
        "confidence_negative": prob_neg,
        "pipeline": pipeline_details,
        "word_contributions": word_contributions,
        "text_stats": text_stats
    }

if __name__ == "__main__":
    # Test block
    from dataset_manager import get_or_download_dataset
    csv_path = get_or_download_dataset()
    metrics = train_and_save_model(csv_path, sample_size=1000)
    print("Metrics of trained dummy LR model:")
    print(metrics["accuracy"])
    
    res = analyze_sentiment_text("This was a spectacular film! Truly beautiful and outstanding masterpiece, though acting was average.")
    print("Inference outcome positive prob:")
    print(res["confidence_positive"])
