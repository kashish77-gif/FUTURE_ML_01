
from flask import Flask, render_template, request
import joblib
import os

app = Flask(__name__)

# Load trained ML model
MODEL_PATH = os.path.join(
    os.path.dirname(__file__),
    "models",
    "ticket_classifier.pkl"
)

model = joblib.load(MODEL_PATH)

# Rule-based priority prediction
def assign_priority(ticket_text):
    text = ticket_text.lower()

    high_keywords = [
        "server down",
        "server is down",
        "server not responding",
        "server is not responding",
        "file server is not responding",
        "system down",
        "system is down",
        "complete outage",
        "critical",
        "all users",
        "all employees",
        "multiple users",
        "business stopped",
        "security breach",
        "data loss",
        "unable to access all"
    ]

    medium_keywords = [
        "not working",
        "not opening",
        "not syncing",
        "freezing",
        "running slowly",
        "slow performance",
        "error",
        "failed",
        "failure",
        "issue",
        "problem",
        "unable to",
        "access denied"
    ]

    if any(keyword in text for keyword in high_keywords):
        return "High"
    elif any(keyword in text for keyword in medium_keywords):
        return "Medium"
    else:
        return "Low"

# Main application route
@app.route("/", methods=["GET", "POST"])
def home():
    category = None
    priority = None
    ticket_text = ""

    if request.method == "POST":
        ticket_text = request.form.get("ticket_text", "").strip()

        if ticket_text:
            category = model.predict([ticket_text])[0]
            priority = assign_priority(ticket_text)

    return render_template(
        "index.html",
        category=category,
        priority=priority,
        ticket_text=ticket_text
    )

if __name__ == "__main__":
    app.run(debug=True)