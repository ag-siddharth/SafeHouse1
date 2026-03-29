"""
SafeHaven Urgency Classifier
==============================
Detects if a user's input signals an emergency/crisis situation
and should trigger immediate display of emergency resources.

Algorithm: Logistic Regression with TF-IDF features
Input: User's text message
Output: Urgency classification (urgent/non_urgent) with confidence score
"""

import json
import os
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline


class UrgencyClassifier:
    def __init__(self, data_path=None):
        if data_path is None:
            data_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'training_data.json')
        
        with open(data_path, 'r') as f:
            self.training_data = json.load(f)
        
        self.pipeline = Pipeline([
            ('tfidf', TfidfVectorizer(
                stop_words='english',
                max_features=3000,
                ngram_range=(1, 2),
                sublinear_tf=True
            )),
            ('clf', LogisticRegression(
                C=1.0,
                class_weight='balanced',  # handle class imbalance
                max_iter=1000,
                random_state=42
            ))
        ])
        
        self._train()
    
    def _train(self):
        """Train the classifier on labeled urgency data."""
        texts = []
        labels = []
        
        for text in self.training_data['urgent']:
            texts.append(text.lower())
            labels.append(1)  # 1 = urgent
        
        for text in self.training_data['non_urgent']:
            texts.append(text.lower())
            labels.append(0)  # 0 = not urgent
        
        self.texts = texts
        self.labels = np.array(labels)
        
        # Fit the pipeline
        self.pipeline.fit(texts, labels)
        
        # Evaluate with cross-validation
        scores = cross_val_score(self.pipeline, texts, labels, cv=5, scoring='f1')
        self.cv_f1_score = round(float(scores.mean()), 4)
        print(f"Urgency Classifier trained. CV F1 Score: {self.cv_f1_score}")
    
    def predict(self, text):
        """
        Classify a user's message as urgent or non-urgent.
        
        Args:
            text (str): User's input text
        
        Returns:
            dict with:
                - is_urgent (bool): Whether the message signals a crisis
                - confidence (float): Model's confidence (0-1)
                - label (str): 'urgent' or 'non_urgent'
        """
        text_lower = text.lower()
        
        # Get prediction and probability
        prediction = self.pipeline.predict([text_lower])[0]
        probabilities = self.pipeline.predict_proba([text_lower])[0]
        
        is_urgent = bool(prediction == 1)
        confidence = float(probabilities[prediction])
        
        return {
            'is_urgent': is_urgent,
            'confidence': round(confidence, 4),
            'label': 'urgent' if is_urgent else 'non_urgent',
            'urgent_probability': round(float(probabilities[1]), 4)
        }
    
    def get_model_info(self):
        """Return model performance metrics."""
        return {
            'model_type': 'Logistic Regression',
            'features': 'TF-IDF (unigrams + bigrams)',
            'training_samples': len(self.texts),
            'cv_f1_score': self.cv_f1_score
        }


# Quick test
if __name__ == '__main__':
    classifier = UrgencyClassifier()
    
    test_messages = [
        "I need help right now, he's going to hurt me",
        "I'm looking for childcare options near Roxbury",
        "I was assaulted and need a safe place tonight",
        "Where can I find job training programs?",
        "I'm scared and have nowhere to go with my kids",
        "I need a mammogram screening",
        "My partner is threatening me and I need to leave",
        "I want to learn about financial literacy programs",
    ]
    
    print(f"\nModel Info: {classifier.get_model_info()}\n")
    
    for msg in test_messages:
        result = classifier.predict(msg)
        status = "🚨 URGENT" if result['is_urgent'] else "✅ Normal"
        print(f"{status} ({result['confidence']:.2f}): {msg}")
