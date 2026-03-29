"""
SafeHaven - Flask Backend
==========================
Serves ML models as REST API endpoints and serves the React frontend.

Endpoints:
    GET  /                     - Serve the frontend
    POST /api/recommend        - Get resource recommendations (ML Model 1)
    POST /api/check-urgency    - Check if message is urgent (ML Model 2)
    GET  /api/neighborhoods    - Get neighborhood risk scores (ML Model 3)
    GET  /api/resources        - Get all resources with optional filters
    GET  /api/resources/<id>   - Get single resource details
    GET  /api/categories       - Get all resource categories
    GET  /api/model-info       - Get info about all ML models
"""

import os
import json
from flask import Flask, request, jsonify, render_template, send_from_directory, send_file
from models import ResourceRecommender, UrgencyClassifier, NeighborhoodScorer

app = Flask(__name__, 
            template_folder='templates',
            static_folder='static')

@app.after_request
def add_cors_headers(response):
    response.headers['Access-Control-Allow-Origin'] = '*'
    response.headers['Access-Control-Allow-Headers'] = 'Content-Type'
    response.headers['Access-Control-Allow-Methods'] = 'GET, POST, OPTIONS'
    return response

# ── Initialize ML Models ───────────────────────────────────────
print("Loading ML models...")
recommender = ResourceRecommender()
urgency_classifier = UrgencyClassifier()
neighborhood_scorer = NeighborhoodScorer()
print("All models loaded successfully!\n")

# ── Load Resource Data ─────────────────────────────────────────
data_dir = os.path.join(os.path.dirname(__file__), 'data')
with open(os.path.join(data_dir, 'women_resources.json'), 'r') as f:
    all_resources = json.load(f)


# ── Frontend Routes ────────────────────────────────────────────

@app.route('/')
def index():
    return send_file('templates/index.html')


# ── API Routes ─────────────────────────────────────────────────

@app.route('/api/recommend', methods=['POST'])
def recommend():
    """
    ML Model 1: Resource Recommender
    
    Request body:
        { "query": "user's description of needs",
          "top_k": 10,
          "category": "optional filter",
          "neighborhood": "optional filter" }
    
    Response:
        { "results": [...], "urgency": {...}, "query": "..." }
    """
    data = request.get_json()
    query = data.get('query', '')
    top_k = data.get('top_k', 10)
    category = data.get('category', None)
    neighborhood = data.get('neighborhood', None)
    
    if not query:
        return jsonify({'error': 'Query is required'}), 400
    
    # Get recommendations from ML model
    results = recommender.recommend(query, top_k=top_k, 
                                    category_filter=category,
                                    neighborhood_filter=neighborhood)
    
    # Also check urgency
    urgency = urgency_classifier.predict(query)
    
    return jsonify({
        'results': results,
        'urgency': urgency,
        'query': query,
        'total_results': len(results)
    })


@app.route('/api/check-urgency', methods=['POST'])
def check_urgency():
    """
    ML Model 2: Urgency Classifier
    
    Request body:
        { "text": "user's message" }
    
    Response:
        { "is_urgent": true/false, "confidence": 0.95, "label": "urgent" }
    """
    data = request.get_json()
    text = data.get('text', '')
    
    if not text:
        return jsonify({'error': 'Text is required'}), 400
    
    result = urgency_classifier.predict(text)
    return jsonify(result)


@app.route('/api/neighborhoods', methods=['GET'])
def neighborhoods():
    """
    ML Model 3: Neighborhood Risk Scores
    
    Response:
        { "neighborhoods": [...], "feature_importances": {...} }
    """
    scores = neighborhood_scorer.get_all_scores()
    importances = neighborhood_scorer.get_feature_importances()
    
    return jsonify({
        'neighborhoods': scores,
        'feature_importances': importances
    })


@app.route('/api/resources', methods=['GET'])
def resources():
    """
    Get all resources with optional filtering.
    
    Query params:
        category (str): Filter by category
        neighborhood (str): Filter by neighborhood
        walk_in (bool): Filter by walk-in availability
    """
    category = request.args.get('category')
    neighborhood = request.args.get('neighborhood')
    walk_in = request.args.get('walk_in')
    
    filtered = all_resources.copy()
    
    if category:
        filtered = [r for r in filtered if r['category'] == category]
    if neighborhood:
        filtered = [r for r in filtered if r['neighborhood'].lower() == neighborhood.lower()]
    if walk_in is not None:
        walk_in_bool = walk_in.lower() == 'true'
        filtered = [r for r in filtered if r['walk_in'] == walk_in_bool]
    
    return jsonify({
        'resources': filtered,
        'total': len(filtered)
    })


@app.route('/api/resources/<int:resource_id>', methods=['GET'])
def get_resource(resource_id):
    """Get a single resource by ID."""
    resource = next((r for r in all_resources if r['id'] == resource_id), None)
    if resource:
        return jsonify(resource)
    return jsonify({'error': 'Resource not found'}), 404


@app.route('/api/categories', methods=['GET'])
def categories():
    """Get all unique categories and their counts."""
    cats = {}
    for r in all_resources:
        cat = r['category']
        cats[cat] = cats.get(cat, 0) + 1
    return jsonify({'categories': cats})


@app.route('/api/model-info', methods=['GET'])
def model_info():
    """Get information about all ML models."""
    return jsonify({
        'recommender': {
            'type': 'TF-IDF + Cosine Similarity',
            'description': 'Matches user needs to relevant resources using NLP',
            'total_resources': len(all_resources)
        },
        'urgency_classifier': urgency_classifier.get_model_info(),
        'neighborhood_scorer': neighborhood_scorer.get_model_info()
    })


@app.route('/api/emergency', methods=['GET'])
def emergency():
    """Return emergency contacts and resources."""
    return jsonify({
        'emergency_contacts': [
            {'name': 'Emergency Services', 'number': '911', 'type': 'emergency'},
            {'name': 'National Domestic Violence Hotline', 'number': '1-800-799-7233', 'type': 'hotline'},
            {'name': 'SAFELINK MA DV Hotline', 'number': '1-877-785-2020', 'type': 'hotline'},
            {'name': 'Boston Emergency Shelter', 'number': '617-534-4440', 'type': 'shelter'},
            {'name': 'BARCC Crisis Hotline', 'number': '617-492-8306', 'type': 'crisis'},
            {'name': 'Crisis Text Line', 'number': 'Text HOME to 741741', 'type': 'text'},
            {'name': 'Suicide & Crisis Lifeline', 'number': '988', 'type': 'crisis'},
        ]
    })


# ── Run ────────────────────────────────────────────────────────

if __name__ == '__main__':
    print("\n" + "="*50)
    print("  SafeHaven - Boston Women's Resource Navigator")
    print("  Running at http://localhost:5000")
    print("="*50 + "\n")
    app.run(debug=True, port=5000)
