import numpy as np
from src.evaluate import incremental_curve, qini_auc, profit_curve, contact_all_profit, uplift_at_k


def synthetic(n=60_000, seed=0):
    """Known ground truth: the email only works for customers with x>0 (effect +0.2); baseline response 0.1."""
    r = np.random.default_rng(seed); x = r.normal(size=n); t = r.integers(0, 2, n)
    p = 0.1 + 0.2 * t * (x > 0); y = (r.random(n) < p).astype(int)
    return x, t, y


def test_oracle_ranking_beats_random_and_reversed():
    x, t, y = synthetic()
    good, rand, bad = qini_auc(x, t, y), qini_auc(np.random.default_rng(1).random(len(x)), t, y), qini_auc(-x, t, y)
    assert good > 0.02 and abs(rand) < 0.004 and bad < -0.02


def test_curve_endpoint_equals_average_treatment_effect_times_n():
    x, t, y = synthetic(); inc = incremental_curve(x, t, y)
    assert np.isclose(inc[-1], len(x) * (y[t == 1].mean() - y[t == 0].mean()), rtol=1e-6)


def test_profit_at_full_budget_equals_contact_everyone():
    x, t, y = synthetic(); v = y * 10.0
    _, p = profit_curve(x, t, v, 0.4, 0.2, np.array([1.0]))
    assert np.isclose(p[0], contact_all_profit(t, v, 0.4, 0.2), rtol=1e-6)


def test_uplift_at_k_is_higher_in_top_than_overall():
    x, t, y = synthetic()
    assert uplift_at_k(x, t, y, 0.3) > uplift_at_k(-x, t, y, 0.3) + 0.15
