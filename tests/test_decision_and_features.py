import pandas as pd
from src.decision import is_holdout, decide, expected_profit
from src.data import build_features


def test_holdout_is_deterministic_and_close_to_rate():
    ids = range(50_000); flags = [is_holdout(i) for i in ids]
    assert flags == [is_holdout(i) for i in ids]
    assert abs(sum(flags) / len(flags) - 0.05) < 0.005


def test_decision_rules():
    assert decide(0.2, 0.4, 10, 0.2, holdout=True) == "holdout_control"       # holdout wins over any score
    assert decide(0.2, 0.4, 10, 0.2, holdout=False) == "contact"
    assert decide(0.03, 0.4, 10, 0.2, holdout=False) == "do_not_contact"       # below break-even uplift 0.05
    assert abs(expected_profit(0.05, 0.4, 10, 0.2)) < 1e-12


def test_features_are_deterministic_with_fixed_columns():
    row = pd.DataFrame([{"recency": 3, "history": 250.0, "mens": 1, "womens": 0, "newbie": 0, "zip_code": "Urban", "channel": "Web"}])
    X = build_features(row)
    assert X.loc[0, "history_bucket"] == 2 and X.loc[0, "zip_Urban"] == 1 and X.loc[0, "channel_Web"] == 1
    assert list(X.columns) == list(build_features(row.assign(zip_code="Rural")).columns)
