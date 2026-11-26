# Fraud Detection, Credit Risk & Compliance Search

**Repo name on GitHub:** `fraud-detection-credit-risk`
**Context:** AI/ML Engineer @ U.S. Bank, Minneapolis, MN (Jul 2021 – Nov 2022)

> Case study of production work. This repo describes the system design and results — it contains no employer code or data.

> ▶ **Includes a runnable demo on synthetic data:** see [Run the demo](#run-the-demo) below.

## What it is
Machine learning systems for credit risk, transaction fraud detection, and compliance knowledge retrieval in a large-scale financial services environment.

## What I built
- Credit risk and customer behavior models on 50TB+ of transaction data
- scikit-learn classification models for fraud detection and transaction risk assessment
- Customer segmentation models for marketing effectiveness
- NLP classification automating 50,000+ monthly compliance documents
- Embedding-based semantic search and RAG prototypes over 10,000+ internal policy pages
- Docker-containerized inference services integrated via REST APIs (1,000+ calls/min)

## Results
- **$2.5M** in potential fraudulent activity flagged
- **-9%** default risk exposure
- **0.89 average F1-score** (ROC-AUC, precision, recall evaluation)
- **+35%** compliance search relevancy · **+12%** marketing conversion · **+7%** recall from tuning
- **-30%** deployment time through containerization

## Tech stack
Python · scikit-learn · Pandas · NumPy · AWS SageMaker · MLflow · SQL Server · Docker · REST APIs · Power BI

## Skills demonstrated
Fraud detection · Credit risk modeling · Financial NLP · Semantic search / RAG · Model evaluation & tuning

---

## Run the demo

[![tests](https://github.com/sai-kumar-mupparthi/fraud-detection-credit-risk/actions/workflows/tests.yml/badge.svg)](https://github.com/sai-kumar-mupparthi/fraud-detection-credit-risk/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)

> **About this demo.** The production system above is described as a case study and contains no employer code or data. This repo also includes a small, runnable demo that applies the same approach at laptop scale on **synthetic / sample data**. Its numbers come from that synthetic data and are not the production results.

```bash
pip install -r requirements-demo.txt
python fraud_demo.py
pytest -q
```

**Sample output**

```text
$ python fraud_demo.py
                fraud_rate: 0.010
       baseline_raw_pr_auc: 0.424
         engineered_pr_auc: 0.636
             engineered_f1: 0.620
  fraud_dollars_caught_pct: 0.572
      alerts_per_1000_txns: 8.281
```

**What's inside `fraud_demo.py`**

- ~120k synthetic card transactions with ~1% fraud, where fraud patterns deliberately overlap with normal behaviour (card-testing, local fraud, legitimate travel)
- Behavioural features computed from **past** transactions only (no look-ahead leakage): spend vs. the customer's own median, 24h velocity, new merchant, night-time
- A customer-level train/validation/test split, so the model is tested on people it has never seen
- Raw-feature baseline vs. engineered-feature gradient boosting, judged on PR-AUC (accuracy is meaningless at 1% fraud)
- F1-optimal threshold chosen on validation, plus the business view: % of fraud dollars caught and alerts per 1,000 transactions
