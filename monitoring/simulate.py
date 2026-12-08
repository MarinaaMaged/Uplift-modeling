"""Production replay with injected drift.

We replay the HELD-OUT test customers in 4 weekly batches as if they were arriving live, scored by a model trained
on the TRAIN split only. Weeks 3-4 are deliberately corrupted:
  (1) population shift   : customers become less recent / lower value (covariate drift)
  (2) effect decay       : 70% of customers' treatment labels become independent of their outcome (the email stops working)
Monitoring must (a) notice the data/score drift, and (b) notice that REALIZED uplift collapsed, using the control group.
In this replay the original experiment's control arm plays the role of the production permanent holdout.
"""
import json, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import *
from src.data import load_raw, split, build_features
from src.uplift import SLogit
from src.decision import is_holdout, expected_profit

OUT = REPORTS_DIR / "monitoring"; OUT.mkdir(parents=True, exist_ok=True)
import joblib
bundle = joblib.load(MODELS_DIR / "uplift_bundle.joblib")
C_REG = bundle["model"].C; V = bundle["value_per_visit"]; BE = OFFER_COST / (MARGIN * V)   # break-even uplift

df = load_raw(); train, test = split(df)
model = SLogit(C_REG).fit(build_features(train), train.visit.values, train.treatment.values)
rng = np.random.default_rng(7)
test = test.sample(frac=1, random_state=7).reset_index(drop=True)
batches = [test.iloc[i] for i in np.array_split(np.arange(len(test)), 4)]


def psi(ref, cur, bins=10):
    """Population Stability Index. <0.1 stable, 0.1-0.25 moderate shift, >0.25 major shift."""
    qs = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    qs[0], qs[-1] = -np.inf, np.inf
    r = np.histogram(ref, qs)[0] / len(ref); c = np.histogram(cur, qs)[0] / len(cur)
    r, c = np.clip(r, 1e-4, None), np.clip(c, 1e-4, None)
    return float(((c - r) * np.log(c / r)).sum())


def inject_drift(b):
    b = b.copy()
    b["recency"] = np.minimum(12, b["recency"] + 4)
    b["history"] = b["history"] * 0.6
    keep = rng.random(len(b)) > 0.7                         # 30% keep the true label; 70% randomised
    b["treatment"] = np.where(keep, b["treatment"], (rng.random(len(b)) < 2 / 3).astype(int))
    return b


def realized_uplift(b, contact):
    t, y = b.treatment.values[contact], b.visit.values[contact]
    n1, n0 = (t == 1).sum(), (t == 0).sum()
    p1, p0 = y[t == 1].mean(), y[t == 0].mean()
    se = np.sqrt(p1 * (1 - p1) / n1 + p0 * (1 - p0) / n0)
    return p1 - p0, 1.96 * se, n1, n0


ref_X = build_features(train); ref_score = model.predict(ref_X)
feat_for_psi = ["recency", "history", "log_history", "history_per_recency"]
rows, ev_paths = [], {}
for w, b in enumerate(batches, start=1):
    b = b.copy().reset_index(drop=True)
    drifted = w >= 3
    if drifted: b = inject_drift(b)
    X = build_features(b); u = model.predict(X)
    contact = expected_profit(u, MARGIN, V, OFFER_COST) > 0
    d, ci, n1, n0 = realized_uplift(b, contact)
    prof_per_contact = MARGIN * V * d - OFFER_COST
    row = {"week": w, "injected_drift": drifted, "n": len(b), "contact_share": contact.mean(),
           "realized_uplift": d, "ci95": ci, "n_contacted": n1, "n_holdout_equiv": n0,
           "realized_profit_per_contact": prof_per_contact, "score_psi": psi(ref_score, u),
           **{f"psi_{f}": psi(ref_X[f].values, X[f].values) for f in feat_for_psi}}
    # Evidently report (feature + score drift) — API differs between versions, so guard it.
    try:
        from evidently import Report
        from evidently.presets import DataDriftPreset
        cols = ["recency", "history", "mens", "womens", "newbie"]
        cur = X[cols].assign(uplift_score=u); rf = ref_X[cols].assign(uplift_score=ref_score)
        snap = Report([DataDriftPreset()]).run(cur, rf)
        p = OUT / f"evidently_week{w}.html"; snap.save_html(str(p)); ev_paths[w] = str(p.name)
        try:
            row["evidently_share_drifted"] = float(
                next(m["value"]["share"] for m in snap.dict()["metrics"] if "DriftedColumnsCount" in m["metric_name"]))
        except Exception:
            pass
    except Exception as e:
        row["evidently_error"] = str(e)[:80]
    rows.append(row)

tl = pd.DataFrame(rows)

# ---- alert rules -----------------------------------------------------------------------------------------------
ref_uplift = tl.loc[~tl.injected_drift, "realized_uplift"].mean()
def alerts(r):
    a = []
    if max(r["score_psi"], *(r[f"psi_{f}"] for f in feat_for_psi)) > 0.25: a.append("DATA/SCORE DRIFT (PSI>0.25)")
    if r["realized_uplift"] + r["ci95"] < BE: a.append("UNPROFITABLE: realized uplift confidently below break-even")
    if r["realized_uplift"] + r["ci95"] < ref_uplift: a.append("RETRAIN: realized uplift significantly below validated level")
    elif r["realized_uplift"] < 0.5 * ref_uplift: a.append("WARNING: realized uplift < 50% of reference")
    return a
tl["alerts"] = [" | ".join(alerts(r)) for _, r in tl.iterrows()]
tl.to_csv(OUT / "monitoring_timeline.csv", index=False)
print(tl[["week", "injected_drift", "realized_uplift", "ci95", "score_psi", "psi_recency", "realized_profit_per_contact", "alerts"]].round(3).to_string(index=False))

# ---- power calculation: how big must the permanent holdout be? --------------------------------------------------
def mde(n_contact, n_hold, p=0.15):   # minimum detectable difference, 80% power, 5% alpha
    return 2.8 * np.sqrt(p * (1 - p) * (1 / n_contact + 1 / n_hold))
pw = [{"customers_per_month": N, "holdout_rate": h, "holdout_n_in_targeted_group": int(N * h * 0.5),
       "min_detectable_uplift": round(float(mde(N * (1 - h) * 0.5, N * h * 0.5)), 4)}
      for N in (20_000, 100_000, 500_000) for h in (0.02, 0.05, 0.10)]
pd.DataFrame(pw).to_csv(OUT / "holdout_power.csv", index=False)

# ---- figure -------------------------------------------------------------------------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(10, 3.7))
c = np.where(tl.injected_drift, "#C44E52", "#4C72B0")
ax[0].errorbar(tl.week, tl.realized_uplift, yerr=tl.ci95, fmt="o", c="k", capsize=4)
ax[0].scatter(tl.week, tl.realized_uplift, c=c, zorder=3, s=60)
ax[0].axhline(ref_uplift, ls=":", c="#4C72B0"); ax[0].text(1.0, ref_uplift + .004, "validated level", fontsize=8, color="#4C72B0")
ax[0].axhline(BE, ls="--", c="grey"); ax[0].text(1.0, BE + .004, f"break-even uplift {BE:.2f}", fontsize=8, color="grey")
ax[0].axvspan(2.5, 4.5, color="#C44E52", alpha=.08); ax[0].set_xticks(tl.week)
ax[0].set_xlabel("Week (red = injected drift)"); ax[0].set_ylabel("Realized uplift in contacted group\n(contacted - holdout, 95% CI)")
ax[0].set_title("Performance monitoring via the holdout")
for _, r in tl[tl.alerts.str.contains("RETRAIN")].iterrows(): ax[0].annotate("RETRAIN\nALERT", (r.week, r.realized_uplift + r.ci95 + .005), ha="center", color="#C44E52", fontsize=8, fontweight="bold")
ax[1].plot(tl.week, tl.score_psi, "o-", label="Score PSI"); ax[1].plot(tl.week, tl.psi_recency, "s-", label="Recency PSI")
ax[1].axhline(0.25, ls="--", c="#C44E52"); ax[1].text(1.0, .27, "major shift (0.25)", fontsize=8, color="#C44E52")
ax[1].axvspan(2.5, 4.5, color="#C44E52", alpha=.08); ax[1].set_xticks(tl.week); ax[1].set_xlabel("Week"); ax[1].set_ylabel("PSI"); ax[1].legend(frameon=False); ax[1].set_title("Data and score drift")
fig.tight_layout(); fig.savefig(OUT / "monitoring_timeline.png", dpi=130)
json.dump({"break_even_uplift": BE, "reference_realized_uplift": float(ref_uplift), "evidently_reports": ev_paths,
           "first_alert_week": int(tl[tl.alerts != ""].week.min()) if (tl.alerts != "").any() else None},
          open(OUT / "summary.json", "w"), indent=1)
print("Evidently:", ev_paths or "unavailable", "| summary saved")
