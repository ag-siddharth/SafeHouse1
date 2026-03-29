"""
SafeHaven Resource Recommender Model
=====================================
Uses TF-IDF vectorization and cosine similarity to match user needs
with the most relevant women's resources in Boston.

Algorithm: TF-IDF + Cosine Similarity
Input: User's natural language description of their needs
Output: Ranked list of resources with relevance scores
"""

import json
import os
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class ResourceRecommender:
    def __init__(self, data_path=None):
        if data_path is None:
            data_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'women_resources.json')
        
        with open(data_path, 'r') as f:
            self.resources = json.load(f)
        
        self.vectorizer = TfidfVectorizer(
            stop_words='english',
            max_features=5000,
            ngram_range=(1, 2),  # unigrams and bigrams for better matching
            sublinear_tf=True    # apply sublinear TF scaling
        )
        
        self._build_corpus()
        self._fit_model()
    
    def _build_corpus(self):
        """
        Build a rich text corpus for each resource by combining
        name, description, services, category, and serves fields.
        This gives the TF-IDF model more signal to match against.
        """
        self.corpus = []
        for r in self.resources:
            text_parts = [
                r.get('name', ''),
                r.get('description', ''),
                ' '.join(r.get('services', [])),
                r.get('category', ''),
                r.get('subcategory', ''),
                r.get('serves', ''),
                r.get('neighborhood', ''),
            ]
            # Repeat services for emphasis — they're the most important signal
            text_parts.append(' '.join(r.get('services', [])))
            combined = ' '.join(text_parts).lower()
            self.corpus.append(combined)
    
    def _fit_model(self):
        """Fit the TF-IDF vectorizer on the resource corpus."""
        self.tfidf_matrix = self.vectorizer.fit_transform(self.corpus)
    
    def recommend(self, user_query, top_k=10, category_filter=None, neighborhood_filter=None):
        """
        Given a user's natural language query, return the top-k most
        relevant resources ranked by cosine similarity.
        
        Args:
            user_query (str): User's description of their needs
            top_k (int): Number of results to return
            category_filter (str): Optional category to filter by
            neighborhood_filter (str): Optional neighborhood to filter by
        
        Returns:
            list of dicts with resource info and similarity score
        """
        # Transform user query using fitted vectorizer
        query_vector = self.vectorizer.transform([user_query.lower()])
        
        # Compute cosine similarity between query and all resources
        similarities = cosine_similarity(query_vector, self.tfidf_matrix).flatten()
        
        # Build results with scores
        results = []
        for idx, score in enumerate(similarities):
            resource = self.resources[idx].copy()
            resource['relevance_score'] = round(float(score), 4)
            results.append(resource)
        
        # Apply filters if specified
        if category_filter:
            results = [r for r in results if r.get('category') == category_filter]
        if neighborhood_filter:
            results = [r for r in results if r.get('neighborhood', '').lower() == neighborhood_filter.lower()]
        
        # Sort by relevance score descending
        results.sort(key=lambda x: x['relevance_score'], reverse=True)
        
        return results[:top_k]
    
    def get_categories(self):
        """Return all unique categories in the dataset."""
        return list(set(r['category'] for r in self.resources))
    
    def get_neighborhoods(self):
        """Return all unique neighborhoods in the dataset."""
        return list(set(r['neighborhood'] for r in self.resources))


# Quick test
if __name__ == '__main__':
    recommender = ResourceRecommender()
    
    test_queries = [
        "I'm a single mom and I need help finding childcare",
        "I need a safe place to stay, I'm experiencing domestic violence",
        "I'm looking for mental health counseling",
        "I need food and basic necessities",
        "I'm pregnant and need prenatal care",
    ]
    
    for query in test_queries:
        print(f"\n{'='*60}")
        print(f"Query: {query}")
        print(f"{'='*60}")
        results = recommender.recommend(query, top_k=3)
        for i, r in enumerate(results):
            print(f"  {i+1}. {r['name']} (score: {r['relevance_score']})")
            print(f"     Category: {r['category']} | {r['neighborhood']}")
