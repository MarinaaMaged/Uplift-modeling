"""Uplift evaluation: you never observe both outcomes for one person, so everything is evaluated by GROUP
(treated vs. control inside the top-k of the ranking)."""
import numpy as np


def _sorted_cums(score, t, y):
    o = np.argsort(-np.asarray(score), kind="stable")
    t = np.asarray(t)[o]; y = np.asarray(y, dtype=float)[o]
    return (np.cumsum(t), np.cumsum(1 - t), np.cumsum(y * t), np.cumsum(y * (1 - t)))


def incremental_curve(score, t, y):
    """inc[n] = estimated incremental outcome if the top-(n+1) customers (by score) are treated (Qini form).
    Returns array of length N; divide by N for 'incremental outcome per customer in the population'."""
    nt, nc, yt, yc = _sorted_cums(score, t, y)
    n = np.arange(1, len(nt) + 1)
    mean_t = yt / np.maximum(nt, 1); mean_c = yc / np.maximum(nc, 1)
    return n * (mean_t - mean_c)


def qini_auc(score, t, y):
    """Area between the model's incremental curve and the random-targeting line, per customer.
    Positive = the ranking concentrates real uplift at the top. Units: incremental outcomes per customer."""
    inc = incremental_curve(score, t, y)
    N = len(inc)
    return float((inc.sum() - inc[-1] * (N + 1) / 2) / N / N)


def uplift_at_k(score, t, y, k=0.2):
    """Observed treated-minus-control difference inside the top k fraction of the ranking."""
    n = int(len(score) * k)
    o = np.argsort(-np.asarray(score), kind="stable")[:n]
    t_, y_ = np.asarray(t)[o], np.asarray(y, dtype=float)[o]
    return float(y_[t_ == 1].mean() - y_[t_ == 0].mean())


def profit_curve(score, t, spend, margin, cost, fracs=None):
    """Profit (per 1,000 customers) as a function of the share of customers contacted, with customers ranked by `score`.
    profit(k) = k * 1000 * (margin * incremental_spend_per_contact_in_top_k - cost_per_contact).
    Incremental spend comes from actual treated-vs-control outcomes in the top k (not from predictions)."""
    if fracs is None:
        fracs = np.linspace(0.02, 1.0, 50)
    nt, nc, st, sc = _sorted_cums(score, t, spend)
    N = len(nt)
    idx = np.clip((fracs * N).astype(int) - 1, 0, N - 1)
    delta = st[idx] / np.maximum(nt[idx], 1) - sc[idx] / np.maximum(nc[idx], 1)
    return fracs, fracs * 1000 * (margin * delta - cost)


def best_profit(score, t, spend, margin, cost, fracs=None):
    f, p = profit_curve(score, t, spend, margin, cost, fracs)
    i = int(np.argmax(p))
    return float(f[i]), float(p[i])


def contact_all_profit(t, spend, margin, cost):
    spend = np.asarray(spend, dtype=float); t = np.asarray(t)
    return 1000 * (margin * (spend[t == 1].mean() - spend[t == 0].mean()) - cost)


def ate_ci(t, y, n_boot=1000, seed=0):
    rng = np.random.default_rng(seed)
    t = np.asarray(t); y = np.asarray(y, dtype=float)
    ate = y[t == 1].mean() - y[t == 0].mean()
    N = len(t); boots = []
    for _ in range(n_boot):
        i = rng.integers(0, N, N)
        tb, yb = t[i], y[i]
        boots.append(yb[tb == 1].mean() - yb[tb == 0].mean())
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(ate), float(lo), float(hi)


def standardized_mean_diff(X, t):
    """Randomization check: |SMD| < 0.1 means treated and control look alike on that feature."""
    t = np.asarray(t); out = {}
    for c in X.columns:
        a, b = X.loc[t == 1, c], X.loc[t == 0, c]
        pooled = np.sqrt((a.var() + b.var()) / 2)
        out[c] = float((a.mean() - b.mean()) / pooled) if pooled > 0 else 0.0
    return out
