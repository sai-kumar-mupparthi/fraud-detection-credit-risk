"""Runnable fraud-detection demo on synthetic, highly imbalanced card transactions.

Public demo only: transactions are generated in ``make_transactions`` (about 1%
fraud). No real customer data, no downloads.

Shows the parts that matter in production fraud work:
  * behavioural feature engineering (amount vs. the customer's own history,
    velocity, new merchant, night-time, distance from home)
  * a raw-feature baseline vs. an engineered-feature gradient-boosted model
  * PR-AUC instead of accuracy, and a decision threshold tuned for F1 on a
    validation split
  * business view: dollars of fraud caught vs. alerts raised

Usage:
    python fraud_demo.py
    python fraud_demo.py --customers 4000
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve
from sklearn.model_selection import GroupShuffleSplit

RAW = ["amount", "hour", "distance_km"]
ENGINEERED = RAW + ["amount_vs_customer_median", "txns_last_24h", "new_merchant", "is_night"]


def make_transactions(customers: int = 3000, seed: int = 11) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for c in range(customers):
        typical = rng.lognormal(3.4, 0.6)            # this customer's usual spend
        n = rng.integers(20, 60)
        t = np.sort(rng.uniform(0, 90 * 24, n))      # hours over ~90 days
        merchants = rng.integers(0, 15, n)
        fraud = rng.random(n) < 0.01
        u = rng.random(n)
        legit_amount = typical * rng.lognormal(0, 0.6, n)
        # Fraud patterns overlap with normal behaviour on purpose:
        # 55% large spend, 30% small "card testing", 15% looks like a normal purchase.
        fraud_amount = np.where(u < 0.55, typical * rng.uniform(2, 8, n),
                                np.where(u < 0.85, typical * rng.uniform(0.02, 0.15, n), legit_amount))
        amount = np.where(fraud, fraud_amount, legit_amount)
        night = np.where(fraud, rng.random(n) < 0.35, rng.random(n) < 0.04)
        hour = np.where(night, rng.integers(0, 6, n), rng.integers(6, 24, n))
        far = np.where(fraud, rng.random(n) < 0.6, rng.random(n) < 0.06)  # legit customers travel too
        distance = np.where(far, rng.exponential(300, n), rng.exponential(8, n))
        merchants = np.where(fraud & (rng.random(n) < 0.7), 100 + rng.integers(0, 1000, n), merchants)
        for i in range(n):
            rows.append((c, t[i], amount[i], hour[i], distance[i], merchants[i], fraud[i]))
    df = pd.DataFrame(rows, columns=["customer", "time_h", "amount", "hour", "distance_km", "merchant", "is_fraud"])
    return add_features(df)


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["customer", "time_h"]).reset_index(drop=True)
    g = df.groupby("customer")
    # Use only *past* transactions so there is no look-ahead leakage.
    past_median = g["amount"].transform(lambda s: s.shift().expanding().median())
    df["amount_vs_customer_median"] = (df["amount"] / past_median).fillna(1.0)
    df["txns_last_24h"] = g["time_h"].transform(
        lambda s: pd.Series(np.searchsorted(s.values, s.values - 24, side="left"), index=s.index).rsub(np.arange(len(s))))
    df["new_merchant"] = (~df.duplicated(["customer", "merchant"])).astype(int)
    df["is_night"] = (df["hour"] < 6).astype(int)
    return df


def best_f1_threshold(y: np.ndarray, scores: np.ndarray) -> float:
    precision, recall, thresholds = precision_recall_curve(y, scores)
    f1 = 2 * precision * recall / np.clip(precision + recall, 1e-9, None)
    return float(thresholds[np.argmax(f1[:-1])])


def run(customers: int = 3000) -> dict[str, float]:
    df = make_transactions(customers)
    # Split by customer so the model is tested on people it has never seen.
    outer = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=0)
    train_idx, test_idx = next(outer.split(df, groups=df["customer"]))
    train, test = df.iloc[train_idx], df.iloc[test_idx]
    inner = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=1)
    fit_idx, val_idx = next(inner.split(train, groups=train["customer"]))
    fit, val = train.iloc[fit_idx], train.iloc[val_idx]

    results = {"fraud_rate": float(df["is_fraud"].mean())}
    for name, cols in (("baseline_raw", RAW), ("engineered", ENGINEERED)):
        model = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0)
        model.fit(fit[cols], fit["is_fraud"])
        results[f"{name}_pr_auc"] = average_precision_score(test["is_fraud"], model.predict_proba(test[cols])[:, 1])

    threshold = best_f1_threshold(val["is_fraud"].to_numpy(), model.predict_proba(val[ENGINEERED])[:, 1])
    flagged = model.predict_proba(test[ENGINEERED])[:, 1] >= threshold
    results["engineered_f1"] = f1_score(test["is_fraud"], flagged)
    fraud_dollars = test.loc[test["is_fraud"], "amount"].sum()
    results["fraud_dollars_caught_pct"] = test.loc[flagged & test["is_fraud"].to_numpy(), "amount"].sum() / fraud_dollars
    results["alerts_per_1000_txns"] = flagged.mean() * 1000
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--customers", type=int, default=3000)
    args = parser.parse_args()
    for name, value in run(args.customers).items():
        print(f"{name:>26}: {value:.3f}")


if __name__ == "__main__":
    main()
