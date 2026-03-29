"""
SafeHaven Neighborhood Need Scorer
====================================
Predicts which Boston neighborhoods have the highest unmet needs
for women's services using health and socioeconomic indicators.

Algorithm: Random Forest Regressor
Input: Neighborhood health/socioeconomic features from CDC PLACES + BPHC data
Output: Risk/need score per neighborhood (0-100, higher = more need)
"""

import json
import os
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import MinMaxScaler


class NeighborhoodScorer:
    def __init__(self, data_path=None):
        if data_path is None:
            data_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'neighborhood_health.json')
        
        with open(data_path, 'r') as f:
            self.neighborhoods = json.load(f)
        
        self.feature_names = [
            'poverty_rate_women',
            'uninsured_rate',
            'mental_health_poor_days',
            'domestic_violence_rate',
            'homelessness_rate',
            'single_mother_pct',
            'food_insecurity_pct',
            'healthcare_access_score',
            'shelter_beds_per_1000',
            'community_centers'
        ]
        
        self.scaler = MinMaxScaler()
        self.model = RandomForestRegressor(
            n_estimators=100,
            max_depth=5,
            random_state=42
        )
        
        self._prepare_data()
        self._train()
    
    def _prepare_data(self):
        """Extract feature matrix from neighborhood data."""
        self.X = []
        self.neighborhood_names = []
        
        for n in self.neighborhoods:
            features = [n[f] for f in self.feature_names]
            self.X.append(features)
            self.neighborhood_names.append(n['neighborhood'])
        
        self.X = np.array(self.X)
        self.X_scaled = self.scaler.fit_transform(self.X)
    
    def _compute_need_score(self, features_scaled):
        """
        Compute a composite need score based on weighted factors.
        Higher poverty, violence, homelessness = higher need.
        Higher healthcare access, shelter beds = lower need.
        
        This serves as the training target for the Random Forest.
        """
        # Feature weights (positive = increases need, negative = decreases need)
        weights = {
            'poverty_rate_women': 0.15,
            'uninsured_rate': 0.12,
            'mental_health_poor_days': 0.12,
            'domestic_violence_rate': 0.15,
            'homelessness_rate': 0.12,
            'single_mother_pct': 0.08,
            'food_insecurity_pct': 0.10,
            'healthcare_access_score': -0.08,   # higher access = lower need
            'shelter_beds_per_1000': -0.04,      # more beds = lower need
            'community_centers': -0.04           # more centers = lower need
        }
        
        score = 0
        for i, fname in enumerate(self.feature_names):
            w = weights[fname]
            score += w * features_scaled[i]
        
        # Normalize to 0-100
        return max(0, min(100, score * 100))
    
    def _train(self):
        """Train the Random Forest on computed need scores."""
        # Generate training targets using composite scoring
        self.y = np.array([
            self._compute_need_score(self.X_scaled[i]) 
            for i in range(len(self.X_scaled))
        ])
        
        # Fit the model
        self.model.fit(self.X_scaled, self.y)
        
        # Get feature importances
        self.feature_importances = dict(zip(
            self.feature_names, 
            [round(float(fi), 4) for fi in self.model.feature_importances_]
        ))
        
        print(f"Neighborhood Scorer trained on {len(self.neighborhoods)} neighborhoods.")
    
    def get_all_scores(self):
        """
        Return need scores for all neighborhoods with full details.
        
        Returns:
            list of dicts sorted by need score (highest first)
        """
        predictions = self.model.predict(self.X_scaled)
        
        results = []
        for i, n in enumerate(self.neighborhoods):
            result = {
                'neighborhood': n['neighborhood'],
                'lat': n['lat'],
                'lng': n['lng'],
                'need_score': round(float(predictions[i]), 1),
                'risk_level': self._score_to_level(predictions[i]),
                'key_factors': self._get_key_factors(i),
                'stats': {
                    'poverty_rate': n['poverty_rate_women'],
                    'uninsured_rate': n['uninsured_rate'],
                    'dv_rate': n['domestic_violence_rate'],
                    'mental_health_days': n['mental_health_poor_days'],
                    'food_insecurity': n['food_insecurity_pct'],
                    'single_mother_pct': n['single_mother_pct'],
                    'healthcare_access': n['healthcare_access_score']
                }
            }
            results.append(result)
        
        results.sort(key=lambda x: x['need_score'], reverse=True)
        return results
    
    def _score_to_level(self, score):
        """Convert numeric score to risk level label."""
        if score >= 70:
            return 'critical'
        elif score >= 50:
            return 'high'
        elif score >= 30:
            return 'moderate'
        else:
            return 'low'
    
    def _get_key_factors(self, idx):
        """Identify the top contributing factors for a neighborhood."""
        factors = []
        n = self.neighborhoods[idx]
        
        if n['poverty_rate_women'] > 20:
            factors.append('High poverty rate')
        if n['domestic_violence_rate'] > 12:
            factors.append('Elevated domestic violence rate')
        if n['uninsured_rate'] > 7:
            factors.append('High uninsured rate')
        if n['food_insecurity_pct'] > 18:
            factors.append('Food insecurity')
        if n['mental_health_poor_days'] > 16:
            factors.append('Mental health concerns')
        if n['healthcare_access_score'] < 65:
            factors.append('Limited healthcare access')
        if n['single_mother_pct'] > 25:
            factors.append('High single mother population')
        
        return factors if factors else ['Within expected ranges']
    
    def get_feature_importances(self):
        """Return Random Forest feature importances."""
        return self.feature_importances
    
    def get_model_info(self):
        """Return model metadata."""
        return {
            'model_type': 'Random Forest Regressor',
            'n_estimators': 100,
            'features_used': self.feature_names,
            'neighborhoods_analyzed': len(self.neighborhoods),
            'feature_importances': self.feature_importances
        }


# Quick test
if __name__ == '__main__':
    scorer = NeighborhoodScorer()
    
    print("\n" + "="*60)
    print("Neighborhood Need Scores (sorted by need)")
    print("="*60)
    
    for result in scorer.get_all_scores():
        level_emoji = {'critical': '🔴', 'high': '🟠', 'moderate': '🟡', 'low': '🟢'}
        emoji = level_emoji.get(result['risk_level'], '⚪')
        print(f"{emoji} {result['neighborhood']:25s} Score: {result['need_score']:5.1f} ({result['risk_level']})")
        if result['key_factors'] and result['key_factors'] != ['Within expected ranges']:
            print(f"   Key factors: {', '.join(result['key_factors'])}")
    
    print(f"\nFeature Importances: {scorer.get_feature_importances()}")
