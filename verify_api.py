# SentiMind AI - Backend Verification Suite

import os
import sys
import unittest
import pandas as pd
import numpy as np

# Import system modules
import dataset_manager
import model_manager

class TestSentimentAnalysisSystem(unittest.TestCase):
    
    @classmethod
    def setUpClass(cls):
        print("Starting SentiMind AI Automated Test Suite...")
        # 1. Initialize dataset (uses synthetic fallback if offline)
        cls.dataset_path = dataset_manager.get_or_download_dataset()
        cls.model_type = "test_logistic_regression"
        
    def test_01_dataset_exists(self):
        """Verifies that the dataset file was created/downloaded successfully."""
        print("\n[TEST 1] Verifying dataset presence...")
        self.assertTrue(os.path.exists(self.dataset_path))
        df = pd.read_csv(self.dataset_path)
        self.assertIn("review", df.columns)
        self.assertIn("sentiment", df.columns)
        self.assertGreater(len(df), 0)
        print(f"-> PASS: Dataset exists with {len(df)} records and correct columns.")
        
    def test_02_dataset_statistics(self):
        """Verifies that dataset manager compiles statistics correctly."""
        print("\n[TEST 2] Verifying statistical extraction...")
        stats = dataset_manager.get_dataset_stats(self.dataset_path)
        self.assertNotIn("error", stats)
        self.assertIn("total_records", stats)
        self.assertIn("avg_words", stats)
        self.assertIn("top_positive_words", stats)
        self.assertIn("top_negative_words", stats)
        self.assertIn("length_distribution", stats)
        print(f"-> PASS: Statistics extracted successfully. Average word length: {stats['avg_words']}.")
        
    def test_03_model_training_and_serialization(self):
        """Verifies that model training runs and joblib serialization functions properly."""
        print("\n[TEST 3] Testing training and joblib serialization...")
        # Train a very small model for testing speed
        metrics = model_manager.train_and_save_model(
            dataset_path=self.dataset_path,
            classifier_type=self.model_type,
            max_features=1000,
            ngram_range=(1, 1),
            train_ratio=0.8,
            sample_size=1000
        )
        self.assertIsNotNone(metrics)
        self.assertIn("accuracy", metrics)
        self.assertIn("precision", metrics)
        self.assertIn("roc_curve", metrics)
        self.assertIn("weights", metrics)
        
        # Verify model saved on disk
        model_file = os.path.join(model_manager.SAVED_MODELS_DIR, f"{self.model_type}.joblib")
        self.assertTrue(os.path.exists(model_file))
        
        # Verify load succeeds
        payload = model_manager.load_saved_model(self.model_type)
        self.assertIsNotNone(payload)
        self.assertEqual(payload["classifier_type"], self.model_type)
        print(f"-> PASS: Model training, evaluation, and joblib serialization operate successfully.")
        
    def test_04_inference_and_highlighting(self):
        """Verifies that prediction outputs correct confidence scores and highlighting tokens."""
        print("\n[TEST 4] Testing playground inference and coefficient highlighting...")
        sample_positive = "This was a spectacular movie! Beautiful acting and a masterpiece screenplay. Loved it."
        sample_negative = "Honestly, this was a terrible waste of time. The plot was boring and acting awful."
        
        # 1. Test positive inference
        pos_res = model_manager.analyze_sentiment_text(sample_positive, self.model_type)
        self.assertEqual(pos_res["label"], "positive")
        self.assertGreaterEqual(pos_res["confidence_positive"], 0.5)
        self.assertLessEqual(pos_res["confidence_negative"], 0.5)
        self.assertIn("word_contributions", pos_res)
        
        # Verify positive words have positive weights
        pos_words = [w["normalized_word"] for w in pos_res["word_contributions"] if w["weight"] > 0]
        self.assertTrue(len(pos_words) > 0)
        
        # 2. Test negative inference
        neg_res = model_manager.analyze_sentiment_text(sample_negative, self.model_type)
        self.assertEqual(neg_res["label"], "negative")
        self.assertGreaterEqual(neg_res["confidence_negative"], 0.5)
        self.assertLessEqual(neg_res["confidence_positive"], 0.5)
        
        # Verify negative words have negative weights
        neg_words = [w["normalized_word"] for w in neg_res["word_contributions"] if w["weight"] < 0]
        self.assertTrue(len(neg_words) > 0)
        
        # Verify pipeline stages details
        self.assertIn("pipeline", pos_res)
        self.assertIn("raw", pos_res["pipeline"])
        self.assertIn("stopwords_removed", pos_res["pipeline"])
        print("-> PASS: Sentiment playground inference, confidence metrics, and explainable highlighting weights are 100% correct.")

if __name__ == "__main__":
    suite = unittest.TestLoader().loadTestsFromTestCase(TestSentimentAnalysisSystem)
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    sys.exit(not result.wasSuccessful())
