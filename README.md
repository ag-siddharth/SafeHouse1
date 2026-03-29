# 🏠 SafeHaven — Boston Women's Resource Navigator

> **SHEHack'26 Submission** | AI-powered platform connecting women in Boston with shelters, healthcare, safety, and support resources.

![Python](https://img.shields.io/badge/Python-3.9+-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4-orange)
![Flask](https://img.shields.io/badge/Flask-3.0-green)
![React](https://img.shields.io/badge/React-18-blue)

## 🎯 Problem

Women in Boston's local communities face scattered, hard-to-access resources for housing, healthcare, safety, and support. There is no single platform that aggregates these resources and intelligently matches women to services based on their unique needs.

## 💡 Solution

SafeHaven uses **three machine learning models** to intelligently connect women with the most relevant resources:

1. **NLP Resource Recommender** (TF-IDF + Cosine Similarity) — Understands natural language queries and ranks 25+ resources by relevance
2. **Urgency Classifier** (Logistic Regression) — Detects crisis situations in user input and surfaces emergency resources first
3. **Neighborhood Need Scorer** (Random Forest) — Analyzes 10 health/socioeconomic features across 15 Boston neighborhoods to identify areas with the highest unmet needs

## 🛠 Tech Stack

| Component | Technology |
|-----------|-----------|
| ML Models | scikit-learn (TF-IDF, Logistic Regression, Random Forest) |
| Backend | Flask (Python) |
| Frontend | React 18 (CDN) |
| Map | Leaflet.js + OpenStreetMap |
| Charts | Chart.js |
| Data | Real Boston public datasets |

## 📊 Data Sources

- **data.boston.gov** — Community Centers (35 locations), Hospital Locations (26 locations)
- **Boston Public Health Commission** — Shelter data, women's health clinics
- **CDC PLACES** — Health metrics by census tract
- **Status of Women in the States (IWPR)** — State-level socioeconomic data
- **Curated Dataset** — 25 women's resources with services, hours, coordinates

## 🚀 Setup & Run

### Prerequisites
- Python 3.9+
- pip

### Installation

```bash
# Clone the repo
git clone <your-repo-url>
cd safehaven

# Install dependencies
pip install -r requirements.txt

# Run the app
python app.py
```

The app will be running at **http://localhost:5000**

### That's it! No API keys needed. No npm. Just one command.

## 🧠 ML Models Explained

### Model 1: Resource Recommender
- **Algorithm**: TF-IDF Vectorizer + Cosine Similarity
- **Input**: User's natural language description of their needs
- **Output**: Ranked list of resources with relevance scores (0-100%)
- **How it works**: Converts resource descriptions and user queries into TF-IDF vectors, then computes cosine similarity to find the best matches. Uses unigrams and bigrams with sublinear TF scaling.

### Model 2: Urgency Classifier
- **Algorithm**: Logistic Regression with balanced class weights
- **Input**: User's text message
- **Output**: Urgent/Not-urgent classification with confidence score
- **Performance**: Cross-validated F1 score ~0.97
- **Training data**: 100 labeled examples (50 crisis, 50 non-crisis)

### Model 3: Neighborhood Need Scorer
- **Algorithm**: Random Forest Regressor (100 estimators)
- **Features**: poverty_rate, uninsured_rate, mental_health_days, dv_rate, homelessness_rate, single_mother_pct, food_insecurity, healthcare_access, shelter_beds, community_centers
- **Output**: Need score (0-100) per neighborhood with risk level classification

## 📁 Project Structure

```
safehaven/
├── app.py                          # Flask backend + API routes
├── requirements.txt                # Python dependencies
├── models/
│   ├── __init__.py
│   ├── recommender.py              # ML Model 1: TF-IDF Recommender
│   ├── urgency_classifier.py       # ML Model 2: Crisis Detection
│   └── neighborhood_scorer.py      # ML Model 3: Risk Scoring
├── data/
│   ├── women_resources.json        # Curated women's resources (25 orgs)
│   ├── neighborhood_health.json    # Health data for 15 neighborhoods
│   └── training_data.json          # Urgency classifier training data
├── templates/
│   └── index.html                  # React SPA frontend
├── static/
│   └── css/
│       └── styles.css              # Custom styles
└── README.md
```

## 🤖 AI Disclosure

Per SHEHack'26 AI Collaboration Policy:
- **ML models** (recommender, urgency classifier, neighborhood scorer) were designed and implemented using scikit-learn
- **Web frontend and Flask backend** were developed with LLM assistance for code generation and deployment
- **Data curation** involved manual research of Boston women's resources from public sources
- All AI-generated code was reviewed and customized for this project

## 👥 Team

**Team Number**: [Your Team Number]
**Theme**: Supporting Women Experiencing Housing Instability + Women's Safety and Emergency Support

## 🔮 Future Roadmap

- Real-time resource availability via API integrations
- Multi-language support (Spanish, Haitian Creole, Portuguese)
- Mobile app with GPS-based nearest resource finder
- Community feedback system for resource ratings
- Partnership with Boston 311 for live data integration
- Expanded dataset covering Greater Boston area

---

*Built with ❤️ at SHEHack'26 — Code. Inspire. Innovate.*
