# app.py
from flask import Flask, render_template, request, redirect, url_for, flash
import sqlite3
import joblib
import os
from datetime import datetime

app = Flask(__name__)
app.secret_key = "aquaalert_secret_key_2026"

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "aquaalert.db")
MODEL_DIR = os.path.join(BASE_DIR, "model")

# ---------------- Load AI models once at startup ----------------
vectorizer = joblib.load(os.path.join(MODEL_DIR, "vectorizer.pkl"))
issue_model = joblib.load(os.path.join(MODEL_DIR, "issue_model.pkl"))
severity_model = joblib.load(os.path.join(MODEL_DIR, "severity_model.pkl"))

# Priority order for sorting the dashboard (lower number = more urgent)
SEVERITY_RANK = {"Critical": 0, "High": 1, "Medium": 2, "Low": 3}


def classify_report(text):
    """Run the AI models on the report text and return (issue_type, severity)."""
    X = vectorizer.transform([text])
    issue_type = issue_model.predict(X)[0]
    severity = severity_model.predict(X)[0]
    return issue_type, severity


def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_db()
    conn.execute("""
        CREATE TABLE IF NOT EXISTS reports (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            description TEXT NOT NULL,
            location TEXT,
            issue_type TEXT,
            severity TEXT,
            status TEXT DEFAULT 'Pending',
            created_at TEXT
        )
    """)
    conn.commit()
    conn.close()


# Create the database table if it doesn't exist yet (runs on every startup,
# whether started by "python app.py" locally or by gunicorn on a server)
init_db()


# ---------------- Routes ----------------

@app.route("/")
def home():
    return render_template("index.html")


@app.route("/report", methods=["GET", "POST"])
def report():
    if request.method == "POST":
        description = request.form.get("description", "").strip()
        location = request.form.get("location", "").strip()

        if not description:
            flash("Please describe the issue before submitting.", "error")
            return redirect(url_for("report"))

        issue_type, severity = classify_report(description)

        conn = get_db()
        conn.execute(
            "INSERT INTO reports (description, location, issue_type, severity, status, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (description, location, issue_type, severity, "Pending",
             datetime.now().strftime("%Y-%m-%d %H:%M"))
        )
        conn.commit()
        conn.close()

        return render_template(
            "result.html",
            description=description,
            location=location,
            issue_type=issue_type,
            severity=severity
        )

    return render_template("report.html")


@app.route("/dashboard")
def dashboard():
    conn = get_db()
    reports = conn.execute("SELECT * FROM reports").fetchall()
    conn.close()

    # Sort by severity priority (Critical first), then most recent first
    reports = sorted(
        reports,
        key=lambda r: (SEVERITY_RANK.get(r["severity"], 4), r["created_at"]),
        reverse=False
    )

    # Simple stats for the dashboard header
    total = len(reports)
    critical_count = sum(1 for r in reports if r["severity"] == "Critical")
    pending_count = sum(1 for r in reports if r["status"] == "Pending")

    return render_template(
        "dashboard.html",
        reports=reports,
        total=total,
        critical_count=critical_count,
        pending_count=pending_count
    )


@app.route("/update_status/<int:report_id>/<string:new_status>")
def update_status(report_id, new_status):
    conn = get_db()
    conn.execute("UPDATE reports SET status = ? WHERE id = ?", (new_status, report_id))
    conn.commit()
    conn.close()
    return redirect(url_for("dashboard"))


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(debug=False, host="0.0.0.0", port=port)