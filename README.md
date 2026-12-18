# ThreatMail — AI-Powered Email Threat & Spam Detector

ThreatMail checks an email before you trust it. Paste the subject, sender and body. The app classifies the email as **Safe**, **Spam** or **Phishing**. It also gives a threat score out of 100. Suspicious phrases get highlighted inside the email text. Every scan is saved to a history dashboard.

## The problem

Phishing emails steal passwords, card details and bank access. Spam wastes time and hides real threats. Small teams often have no quick way to check a doubtful email. ThreatMail gives a clear verdict in seconds. It also explains the verdict in plain language.

## Features

- Three-way classification: Safe, Spam or Phishing
- Threat score with Low, Medium or High risk band
- Probability bars for all three classes
- Suspicious phrase highlighting inside the pasted email
- Plain-language reasons for every verdict
- Detection of credential requests, urgency pressure, prize bait, shortened links, raw IP links and risky domains
- Sender check for free mailboxes claiming to be a bank or big company
- One-click sample emails for phishing, spam and safe cases
- Scan history dashboard with counts, average threat score and a 7-day chart
- CSV export of all scans
- REST API for integration with other tools
- Responsive dark interface with a matching shield favicon

## How the model works

The model uses TF-IDF text features with word unigrams and bigrams. A Logistic Regression classifier learns from a reproducible dataset of 960 labelled emails. The dataset covers everyday mail, promotional spam and credential phishing. A held-out test set of 192 emails measures accuracy, precision, recall and F1 per class. Rule-based security signals then adjust the threat score. This hybrid design keeps the verdict explainable.

Note: the training data is synthetic. It demonstrates the full pipeline clearly. A production version would train on a real labelled email corpus.

## Tech stack

- Python with Flask
- scikit-learn for TF-IDF and Logistic Regression
- SQLite for scan history
- HTML, CSS and vanilla JavaScript for the interface
- pytest for automated tests

## Run it locally

```bash
pip install -r requirements.txt
python app.py
```

Open http://localhost:5000 in your browser. Load a sample email or paste your own. Press **Scan for threats**.

## API

```bash
curl -X POST http://localhost:5000/api/analyze \
  -H "Content-Type: application/json" \
  -d '{"subject":"Verify now","sender":"alerts@bank.xyz","body":"Dear customer, verify your password immediately at http://bit.ly/abc"}'
```

The response contains the verdict, class probabilities, threat score, risk band, signals and highlighted phrases.

## Tests

```bash
pytest tests -q
```

Eight tests cover phishing detection, spam detection, safe mail, input validation, probability totals, the dashboard, CSV export and model metrics.

## Use case

A small business, clinic or school office can paste any doubtful email into ThreatMail before clicking a link. Staff get a fast second opinion. The history dashboard shows how many threats were caught over time.

Built by Ashna Irfan, BS Artificial Intelligence student at Green International University, Lahore.
