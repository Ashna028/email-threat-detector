"""ThreatMail - AI-Powered Email Threat and Spam Detector.

Flask + scikit-learn (TF-IDF + Logistic Regression) web app that classifies
an email as Safe, Spam or Phishing, explains the verdict with highlighted
suspicious phrases, and keeps a scan history dashboard.
"""
import csv
import io
import os
import random
import re
import sqlite3
from datetime import datetime, timedelta

from flask import Flask, Response, g, jsonify, render_template, request
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

BASE = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.environ.get("THREATMAIL_DB", os.path.join(BASE, "threatmail.db"))
app = Flask(__name__)

# ---------------------------------------------------------------- dataset
SAFE = [
    "Hi team, the meeting is moved to {time}. Please bring the {doc}. Thanks, {name}",
    "Dear {name}, your appointment is confirmed for {time}. Reply to reschedule if needed.",
    "Hello, attached is the {doc} you requested. Let me know if you need anything else. Regards, {name}",
    "Reminder: the project review is tomorrow at {time} in room 204. Please update your slides.",
    "Hi {name}, lunch tomorrow at {time}? The new cafe near the office looks good.",
    "Your monthly statement is ready in the app. No action is needed from your side.",
    "Thank you for your order. Your parcel will arrive on {day}. Track it in your account.",
    "Dear student, classes resume on {day}. The timetable is posted on the notice board.",
    "Hi, I reviewed the {doc}. Small edits are marked in comments. Great work overall.",
    "Your flight booking is confirmed. Check in opens 24 hours before departure on {day}.",
    "Hello {name}, the library book you reserved is ready for pickup at the front desk.",
    "Dear customer, a new sign in to your account was recorded. If this was you, no action is needed. Open the official app to review activity.",
    "Hi {name}, your password was changed successfully. Contact support through the official website if you did not do this.",
    "Your subscription renews on {day}. You can manage billing from your account settings page.",
    "Security tip from IT: never share your password by email. Report suspicious messages to the helpdesk.",
    "Team, sprint planning starts at {time}. Please add your tasks to the board before then.",
]
SPAM = [
    "WINNER! You won a free {prize}. Claim your prize now, offer ends today! Click here to collect",
    "Make money fast working from home. Earn {money} per week with no experience. Join now!",
    "Huge discount sale! {pct}% off everything. Buy now before stock runs out. Limited offer!",
    "You are selected for a free {prize}. No purchase needed. Claim now, hurry, act fast!",
    "Cheap loans approved instantly. Borrow {money} today with zero checks. Apply now!",
    "Lose weight fast with this miracle pill. Guaranteed results in 7 days. Order now!",
    "Congratulations! Your number won {money} in the lottery draw. Send details to claim.",
    "Best crypto investment. Double your money in 30 days. Guaranteed profit, join today!",
    "Free gift cards for lucky users. Claim your {prize} before midnight. Do not miss out!",
    "Work from home and earn {money} monthly. No skills needed. Sign up free today!",
    "Mega sale ends tonight. {pct}% discount on branded watches. Shop now, stock limited!",
    "You won a free holiday trip. Claim your voucher now. Offer valid for today only!",
    "Dear friend, I have a business proposal worth {money}. Reply for details about this opportunity.",
    "Your weekly deals newsletter: save on electronics, travel offers inside. Unsubscribe anytime.",
    "Investors wanted for a new project. High returns promised. Reply to learn more today.",
]
PHISHING = [
    "Dear customer, your account has been suspended. Verify your password immediately at {link} or it will be closed.",
    "Security alert: unusual login detected. Confirm your identity now by entering your password at {link}",
    "Your bank account will be locked within 24 hours. Update your card details here {link} to avoid suspension.",
    "Dear user, we could not process your payment. Re-enter your credit card number at {link} urgently.",
    "IT helpdesk: your mailbox is full. Login with your username and password at {link} to keep access.",
    "You have a pending refund. Enter your bank account details at {link} to receive the money today.",
    "Warning: your account shows suspicious activity. Verify now at {link} and confirm your PIN.",
    "Dear employee, payroll update required. Submit your login credentials at {link} before end of day.",
    "Your parcel is held at customs. Pay the release fee and confirm your card at {link} immediately.",
    "Account verification required. Failure to confirm your password at {link} will disable your account.",
    "Security team: reset your password now at {link}. Your current password expires in 2 hours.",
    "Dear customer, confirm your identity to unlock your account. Enter your OTP code at {link}",
    "Hello {name}, please review the attached invoice and sign in at {link} to approve payment.",
    "Hi, this is support. We noticed a problem with your account. Please confirm your details at {link}.",
    "Dear {name}, your document is ready. Open {link} and enter your login to download it.",
]
NAMES = ["Ali", "Sara", "Ahmed", "Fatima", "Bilal", "Ayesha", "Usman", "Hira", "Omar", "Zainab"]
DOCS = ["quarterly report", "project proposal", "budget sheet", "design draft", "meeting notes"]
PRIZES = ["iPhone", "gift card", "holiday voucher", "smartwatch", "cash bonus"]
LINKS = ["http://secure-verify-login.xyz", "http://bit.ly/3xK9p", "http://192.168.4.21/login",
         "https://account-check-now.top", "http://tinyurl.com/verify-me"]


def build_dataset(n_per_class=320, seed=42):
    rng = random.Random(seed)
    rows = []
    for label, templates in (("safe", SAFE), ("spam", SPAM), ("phishing", PHISHING)):
        for _ in range(n_per_class):
            text = rng.choice(templates).format(
                name=rng.choice(NAMES), doc=rng.choice(DOCS), prize=rng.choice(PRIZES),
                link=rng.choice(LINKS), money=f"${rng.choice([500, 1000, 5000, 10000]):,}",
                pct=rng.choice([50, 70, 80, 90]),
                time=rng.choice(["9 AM", "11 AM", "2 PM", "4 PM"]),
                day=rng.choice(["Monday", "Tuesday", "Friday", "next week"]))
            words = text.split()
            if len(words) > 8 and rng.random() < 0.35:
                words = [w for w in words if rng.random() > 0.12]
                text = " ".join(words)
            if rng.random() < 0.25:
                text += " " + rng.choice(["Please review soon.", "Thank you.", "Act now!",
                                           "Do not delay.", "Best regards."])
            rows.append((text, label))
    rng.shuffle(rows)
    return rows


def train_model():
    rows = build_dataset()
    texts = [r[0] for r in rows]
    labels = [r[1] for r in rows]
    x_train, x_test, y_train, y_test = train_test_split(
        texts, labels, test_size=0.2, random_state=42, stratify=labels)
    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=4000, sublinear_tf=True)),
        ("clf", LogisticRegression(max_iter=1000, C=4.0)),
    ])
    pipe.fit(x_train, y_train)
    pred = pipe.predict(x_test)
    report = classification_report(y_test, pred, output_dict=True, zero_division=0)
    metrics = {
        "accuracy": round(float(accuracy_score(y_test, pred)) * 100, 1),
        "train_size": len(x_train), "test_size": len(x_test),
        "per_class": {k: {"precision": round(v["precision"] * 100, 1),
                          "recall": round(v["recall"] * 100, 1),
                          "f1": round(v["f1-score"] * 100, 1)}
                      for k, v in report.items() if k in ("safe", "spam", "phishing")},
    }
    return pipe, metrics


MODEL, METRICS = train_model()

# ---------------------------------------------------------------- signals
SIGNAL_RULES = [
    (r"\b(password|pin|otp|credentials|card details|credit card|bank account details)\b",
     "Asks for sensitive credentials", 22),
    (r"\b(verify|confirm your identity|account (has been )?suspended|account will be locked|unusual login)\b",
     "Account threat or fake verification request", 18),
    (r"\b(urgent|immediately|within 24 hours|act now|expires in|before midnight|ends today|hurry)\b",
     "Pressure and urgency language", 12),
    (r"\b(won|winner|prize|lottery|free gift|claim now|congratulations)\b",
     "Prize or lottery bait", 14),
    (r"\b(guaranteed|double your money|make money fast|earn .{0,12}per (week|month)|no experience)\b",
     "Too-good-to-be-true money promise", 14),
    (r"https?://(bit\.ly|tinyurl\.com|t\.co)/", "Shortened link hides the real destination", 16),
    (r"https?://\d{1,3}(\.\d{1,3}){3}", "Link points to a raw IP address", 20),
    (r"https?://[^\s]*\.(xyz|top|click|zip)\b", "Link uses a high-risk domain ending", 14),
    (r"\b(click here|login at|sign in at|update your .{0,15}here)\b",
     "Pushes you to click and sign in", 10),
]


def find_signals(text):
    signals, phrases = [], []
    for pattern, label, weight in SIGNAL_RULES:
        for match in re.finditer(pattern, text, flags=re.IGNORECASE):
            phrases.append(match.group(0))
            if label not in [s["label"] for s in signals]:
                signals.append({"label": label, "weight": weight, "example": match.group(0)})
            break
    caps = [w for w in re.findall(r"[A-Za-z]{4,}", text) if w.isupper()]
    if len(caps) >= 2:
        signals.append({"label": "Shouting in capital letters", "weight": 6, "example": caps[0]})
    if text.count("!") >= 3:
        signals.append({"label": "Excessive exclamation marks", "weight": 6, "example": "!!!"})
    return signals, sorted(set(phrases), key=len, reverse=True)


def analyze(subject, sender, body):
    text = f"{subject} {body}".strip()
    proba = MODEL.predict_proba([text])[0]
    classes = list(MODEL.classes_)
    probs = {c: round(float(proba[classes.index(c)]) * 100, 1) for c in classes}
    verdict = max(probs, key=probs.get)
    signals, phrases = find_signals(text)
    rule_boost = min(sum(s["weight"] for s in signals), 45)
    threat = probs.get("phishing", 0) + 0.55 * probs.get("spam", 0)
    threat = round(min(100.0, threat + (rule_boost if verdict != "safe" else rule_boost * 0.35)), 1)
    if verdict == "phishing" or threat >= 65:
        band, action = "High", "Do not click any link. Delete it or report it to your IT team."
    elif verdict == "spam" or threat >= 35:
        band, action = "Medium", "Treat it as junk. Do not reply or buy anything from it."
    else:
        band, action = "Low", "This looks like a normal email. Still check the sender before acting."
    sender_note = None
    if sender and re.search(r"@(gmail|yahoo|hotmail|outlook)\.", sender, re.I) and \
            re.search(r"\b(bank|paypal|microsoft|apple|amazon|helpdesk|security)\b", text, re.I):
        sender_note = "Sender uses a free mailbox while claiming to be a bank or big company."
        threat = round(min(100.0, threat + 10), 1)
    return {"verdict": verdict, "probabilities": probs, "threat_score": threat,
            "band": band, "action": action, "signals": signals,
            "phrases": phrases, "sender_note": sender_note}


# ---------------------------------------------------------------- storage
def db():
    if "db" not in g:
        g.db = sqlite3.connect(DB_PATH)
        g.db.row_factory = sqlite3.Row
    return g.db


@app.teardown_appcontext
def close_db(_exc):
    conn = g.pop("db", None)
    if conn:
        conn.close()


def init_db():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""CREATE TABLE IF NOT EXISTS scans(
        id INTEGER PRIMARY KEY AUTOINCREMENT, subject TEXT, sender TEXT,
        snippet TEXT, verdict TEXT, threat_score REAL, band TEXT,
        created_at TEXT)""")
    count = conn.execute("SELECT COUNT(*) FROM scans").fetchone()[0]
    if count == 0:
        seeds = [
            ("Account suspended", "alerts@secure-verify.xyz",
             "Dear customer, your account has been suspended. Verify your password immediately at http://bit.ly/3xK9p"),
            ("You won a prize", "promo@deals-now.top",
             "WINNER! You won a free iPhone. Claim your prize now, offer ends today!"),
            ("Meeting moved", "sara@company.com",
             "Hi team, the meeting is moved to 2 PM. Please bring the quarterly report. Thanks, Sara"),
            ("Payroll update", "hr@company-mail.xyz",
             "Dear employee, payroll update required. Submit your login credentials at http://192.168.4.21/login"),
            ("Your parcel", "shop@store.com",
             "Thank you for your order. Your parcel will arrive on Friday. Track it in your account."),
            ("Huge sale", "sales@mega-deals.top",
             "Huge discount sale! 90% off everything. Buy now before stock runs out. Limited offer!"),
        ]
        for i, (subject, sender, body) in enumerate(seeds):
            result = analyze(subject, sender, body)
            when = (datetime.now() - timedelta(days=len(seeds) - i)).isoformat(timespec="seconds")
            conn.execute("INSERT INTO scans(subject,sender,snippet,verdict,threat_score,band,created_at)"
                         " VALUES(?,?,?,?,?,?,?)",
                         (subject, sender, body[:140], result["verdict"],
                          result["threat_score"], result["band"], when))
    conn.commit()
    conn.close()


init_db()

SAMPLES = {
    "phishing": {"subject": "Security alert: verify now", "sender": "security@bank-alerts.xyz",
                 "body": "Dear customer, unusual login detected. Your account will be locked within 24 hours. Confirm your identity and enter your password at http://secure-verify-login.xyz immediately."},
    "spam": {"subject": "You are a WINNER", "sender": "promo@prize-center.top",
             "body": "Congratulations! You won a free gift card and $5,000 cash bonus. Claim now before midnight. Guaranteed prize, act fast, do not miss out!"},
    "safe": {"subject": "Project review tomorrow", "sender": "ahmed@company.com",
             "body": "Hi team, the project review is tomorrow at 11 AM in room 204. Please update your slides and bring the budget sheet. Thanks, Ahmed"},
}


@app.route("/")
def index():
    return render_template("index.html", metrics=METRICS, samples=SAMPLES)


@app.route("/api/analyze", methods=["POST"])
def api_analyze():
    data = request.get_json(silent=True) or {}
    body = (data.get("body") or "").strip()
    subject = (data.get("subject") or "").strip()
    sender = (data.get("sender") or "").strip()
    if len(body) < 10:
        return jsonify({"error": "Paste at least a short email body to scan."}), 400
    result = analyze(subject, sender, body)
    conn = db()
    conn.execute("INSERT INTO scans(subject,sender,snippet,verdict,threat_score,band,created_at)"
                 " VALUES(?,?,?,?,?,?,?)",
                 (subject or "(no subject)", sender, body[:140], result["verdict"],
                  result["threat_score"], result["band"],
                  datetime.now().isoformat(timespec="seconds")))
    conn.commit()
    return jsonify(result)


@app.route("/api/dashboard")
def api_dashboard():
    conn = db()
    rows = conn.execute("SELECT * FROM scans ORDER BY id DESC").fetchall()
    counts = {"safe": 0, "spam": 0, "phishing": 0}
    for r in rows:
        counts[r["verdict"]] = counts.get(r["verdict"], 0) + 1
    days = []
    for offset in range(6, -1, -1):
        day = (datetime.now() - timedelta(days=offset)).date().isoformat()
        days.append({"day": day[5:], "count": sum(1 for r in rows if r["created_at"][:10] == day)})
    return jsonify({
        "total": len(rows), "counts": counts, "days": days,
        "avg_threat": round(sum(r["threat_score"] for r in rows) / len(rows), 1) if rows else 0,
        "history": [dict(r) for r in rows[:12]],
        "metrics": METRICS,
    })


@app.route("/api/export.csv")
def export_csv():
    rows = db().execute("SELECT * FROM scans ORDER BY id DESC").fetchall()
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["id", "subject", "sender", "verdict", "threat_score", "band", "created_at"])
    for r in rows:
        writer.writerow([r["id"], r["subject"], r["sender"], r["verdict"],
                         r["threat_score"], r["band"], r["created_at"]])
    return Response(buf.getvalue(), mimetype="text/csv",
                    headers={"Content-Disposition": "attachment; filename=threatmail-scans.csv"})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)
