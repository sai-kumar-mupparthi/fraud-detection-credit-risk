import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fraud_demo import add_features, run  # noqa: E402


def test_engineered_features_beat_baseline():
    r = run(1500)
    assert r["engineered_pr_auc"] > r["baseline_raw_pr_auc"]
    assert r["engineered_f1"] > 0.4


def test_velocity_feature_uses_only_past():
    df = pd.DataFrame({"customer": [1, 1, 1], "time_h": [0.0, 1.0, 30.0], "amount": [10.0, 10.0, 10.0],
                       "hour": [12, 12, 12], "distance_km": [1.0, 1.0, 1.0], "merchant": [1, 1, 2], "is_fraud": [0, 0, 0]})
    out = add_features(df)
    assert out["txns_last_24h"].tolist() == [0, 1, 0]
    assert out["new_merchant"].tolist() == [1, 0, 1]
