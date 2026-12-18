import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
os.environ["THREATMAIL_DB"] = tempfile.mktemp(suffix=".db")

import app as threatmail  # noqa: E402

client = threatmail.app.test_client()


def test_home_loads():
    r = client.get("/")
    assert r.status_code == 200
    assert b"Threat" in r.data
    assert b"favicon" not in r.data  # icon is an inline SVG link
    assert b"data:image/svg+xml" in r.data


def test_phishing_detected():
    r = client.post("/api/analyze", json={
        "subject": "Account suspended", "sender": "alerts@bank.xyz",
        "body": "Dear customer, your account has been suspended. Verify your "
                "password immediately at http://bit.ly/3xK9p or it will be closed."})
    d = r.get_json()
    assert d["verdict"] == "phishing"
    assert d["threat_score"] >= 65
    assert d["signals"]


def test_spam_detected():
    r = client.post("/api/analyze", json={
        "subject": "WINNER", "sender": "promo@deals.top",
        "body": "Congratulations! You won a free iPhone and a cash prize. "
                "Claim now before midnight, guaranteed winner, act fast!"})
    assert r.get_json()["verdict"] == "spam"


def test_safe_detected():
    r = client.post("/api/analyze", json={
        "subject": "Meeting moved", "sender": "sara@company.com",
        "body": "Hi team, the meeting is moved to 2 PM. Please bring the "
                "quarterly report. Thanks, Sara"})
    d = r.get_json()
    assert d["verdict"] == "safe"
    assert d["band"] == "Low"


def test_short_body_rejected():
    r = client.post("/api/analyze", json={"body": "hi"})
    assert r.status_code == 400


def test_probabilities_sum_to_100():
    d = threatmail.analyze("Hello", "a@b.com",
                           "Reminder: the project review is tomorrow at 11 AM.")
    assert abs(sum(d["probabilities"].values()) - 100) < 1.0


def test_dashboard_and_csv():
    d = client.get("/api/dashboard").get_json()
    assert d["total"] >= 6
    assert d["metrics"]["accuracy"] > 80
    r = client.get("/api/export.csv")
    assert r.status_code == 200
    assert b"verdict" in r.data


def test_model_metrics():
    assert threatmail.METRICS["train_size"] > 500
    assert set(threatmail.METRICS["per_class"]) == {"safe", "spam", "phishing"}
