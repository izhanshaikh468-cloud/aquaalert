# AquaAlert 💧

**AI-Powered Water Issue Reporting & Triage System**
Built for the Lenovo LEAP Capstone Project — SDG 6: Clean Water and Sanitation.

## Problem
Communities have no centralized, intelligent way to report water issues (contamination,
leakage, supply shortage, sewage mixing, infrastructure damage). Reports go into unsorted
queues, so critical health hazards (e.g. sewage contaminating drinking water) get the same
priority as a minor leak — delaying urgent response.

## Solution
AquaAlert lets citizens submit a text description of a water issue. A custom-trained NLP
model (TF-IDF + Logistic Regression, built with scikit-learn) automatically:
1. Classifies the **issue type** — Contamination, Leakage, Supply Shortage, Sewage Mixing,
   Infrastructure Damage, or Other.
2. Assigns a **severity level** — Critical, High, Medium, or Low.

Reports are then shown to municipal administrators on a dashboard automatically sorted by
severity, so the most urgent health-risk issues surface first.

## Tech Stack
- **Backend:** Python, Flask
- **AI/ML:** scikit-learn (TF-IDF vectorizer + Logistic Regression, custom-trained on a
  labeled dataset of water issue reports)
- **Database:** SQLite
- **Frontend:** HTML, CSS (Jinja2 templates)

## Project Structure
```
aquaalert/
├── app.py                  # Flask application (routes, DB, AI integration)
├── requirements.txt
├── model/
│   ├── train_data.py       # Labeled training dataset
│   ├── train_model.py      # Trains and saves the classifier
│   ├── vectorizer.pkl      # Saved TF-IDF vectorizer
│   ├── issue_model.pkl     # Saved issue-type classifier
│   └── severity_model.pkl  # Saved severity classifier
├── templates/
│   ├── base.html
│   ├── index.html
│   ├── report.html
│   ├── result.html
│   └── dashboard.html
└── static/
    └── style.css
```

## How to Run Locally

1. Install dependencies:
   ```
   pip install -r requirements.txt
   ```
2. (Optional) Retrain the model — pre-trained `.pkl` files are already included:
   ```
   cd model
   python train_model.py
   cd ..
   ```
3. Run the app:
   ```
   python app.py
   ```
4. Open your browser at: `http://127.0.0.1:5000`

## Features
- AI-powered automatic classification of issue type and severity on report submission
- Admin dashboard with reports sorted by AI-assigned priority (Critical first)
- Status tracking: Pending → In Progress → Resolved
- Clean, responsive UI

## Future Scope
- Image-based contamination detection using a CNN on uploaded water photos
- SMS/WhatsApp-based reporting for low-connectivity users
- Geographic clustering of reports to predict high-risk zones before they escalate
- Multi-language support (Marathi/Hindi) for wider accessibility
- Larger, more diverse training dataset to improve classifier accuracy

## Author
Izhan — Lenovo LEAP Internship Capstone Project
