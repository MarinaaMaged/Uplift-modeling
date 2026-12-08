"""Full offline pipeline: randomization checks -> CV model selection -> held-out test evaluation with bootstrap CIs
-> profit optimisation + sensitivity -> explainability -> artifact export -> MLflow logging."""
import json, sys, warnings
from pathlib import Path
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.tree import DecisionTreeRegressor, export_text

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import *
from src.data import load_raw, build_features, split
from src.uplift import (ResponseBaseline, SLearner, TLearner, XLearner, TransformedOutcome, SLogit, TLogit, RandomScore)
from src.evaluate import (qini_auc, uplift_at_k, profit_curve, contact_all_profit, ate_ci, standardized_mean_diff,
                          incremental_curve)

warnings.filterwarnings("ignore")
REPORTS_DIR.mkdir(exist_ok=True, parents=True); MODELS_DIR.mkdir(exist_ok=True, parents=True)
(FIG := REPORTS_DIR / "figures").mkdir(exist_ok=True)
plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False, "font.size": 9})
N_BOOT, FRACS = 300, np.linspace(0.02, 1.0, 50)
res = {}  # everything that goes into metrics.json

# ------------------------------------------------------------------ data
df = load_raw(); train, test = split(df)
Xtr, Xte = build_features(train), build_features(test)
ttr, ytr, str_ = train.treatment.values, train.visit.values, train.spend.values
tte, yte, ste = test.treatment.values, test.visit.values, test.spend.values

# ---- Day 1: is the experiment randomized, and is there an average effect at all? ----
smd = standardized_mean_diff(Xtr, ttr)
res["max_abs_smd"] = max(abs(v) for v in smd.values())
res["ate_visit"] = ate_ci(ttr, ytr); res["ate_spend"] = ate_ci(ttr, str_)
res["visit_rate_control"] = float(ytr[ttr == 0].mean()); res["visit_rate_treated"] = float(ytr[ttr == 1].mean())
# value of one extra returning customer, derived from the data: incremental spend per incremental visit
VALUE_PER_VISIT = float((str_[ttr == 1].mean() - str_[ttr == 0].mean()) / (ytr[ttr == 1].mean() - ytr[ttr == 0].mean()))
res["value_per_visit_data"] = VALUE_PER_VISIT
VALUE_PER_VISIT = round(VALUE_PER_VISIT)           # use a round, stated assumption ($10)
res["value_per_visit_assumed"] = VALUE_PER_VISIT
per_contact_value = MARGIN * VALUE_PER_VISIT        # profit from one incremental returning customer
res["breakeven_uplift"] = OFFER_COST / per_contact_value

fig, ax = plt.subplots(figsize=(5.5, 3.6))
s = pd.Series(smd).sort_values(); ax.barh(s.index, s.values, color="#4C72B0")
ax.axvline(-0.1, ls="--", c="grey"); ax.axvline(0.1, ls="--", c="grey")
ax.set_title("Randomization check: standardized mean difference\n(treated vs control; |SMD|<0.1 = balanced)"); ax.set_xlim(-0.2, 0.2)
fig.tight_layout(); fig.savefig(FIG / "01_balance.png"); plt.close(fig)

# ------------------------------------------------------------------ model zoo
def zoo():
    return {"Random": RandomScore, "Response model (baseline)": ResponseBaseline,
            "S-learner (LightGBM)": SLearner, "T-learner (LightGBM)": TLearner, "X-learner (LightGBM)": XLearner,
            "Transformed outcome (LightGBM)": TransformedOutcome, "T-logit": lambda: TLogit(0.05)}
C_GRID = [0.1, 0.03, 0.01, 0.003]

# ------------------------------------------------------------------ CV model selection (TRAIN only, test untouched)
def cv_scores(make, seeds=(1, 2, 3)):
    outs = []
    for sd in seeds:
        o = np.zeros(len(train))
        for a, b in StratifiedKFold(5, shuffle=True, random_state=sd).split(Xtr, ttr * 2 + ytr):
            o[b] = make().fit(Xtr.iloc[a], ytr[a], ttr[a]).predict(Xtr.iloc[b])
        outs.append(o)
    return outs

cands = dict(zoo()); cands.update({f"S-logit C={c}": (lambda c=c: SLogit(c)) for c in C_GRID})
cv_rows = []
for name, mk in cands.items():
    outs = cv_scores(mk)
    q = [qini_auc(o, ttr, ytr) for o in outs]
    cv_rows.append({"model": name, "cv_qini_auc": np.mean(q), "cv_qini_sd": np.std(q),
                    "cv_uplift@20%": np.mean([uplift_at_k(o, ttr, ytr, .2) for o in outs])})
cv = pd.DataFrame(cv_rows).sort_values("cv_qini_auc", ascending=False)
cv.to_csv(REPORTS_DIR / "cv_model_selection.csv", index=False)
print(cv.round(5).to_string(index=False))
# Pre-registered selection rule: the uplift learner with the best cross-validated Qini AUC on TRAIN.
uplift_only = cv[~cv.model.isin(["Random", "Response model (baseline)"])]
best_name = uplift_only.iloc[0].model; res["selected_model"] = best_name
print("Selected:", best_name)

# ------------------------------------------------------------------ fit on train, evaluate ONCE on the test set
final = {n: (mk() if callable(mk) else mk) for n, mk in cands.items() if not n.startswith("S-logit C=") or n == best_name}
fitted = {n: m.fit(Xtr, ytr, ttr) for n, m in final.items()}
test_scores = {n: m.predict(Xte) for n, m in fitted.items()}
sel = test_scores[best_name]
uplift_val = yte * VALUE_PER_VISIT      # outcome in $ for profit curves (visit x value per visit)

rng = np.random.default_rng(0); boot_idx = [rng.integers(0, len(test), len(test)) for _ in range(N_BOOT)]
show = ["Random", "Response model (baseline)", "S-learner (LightGBM)", "T-learner (LightGBM)", "X-learner (LightGBM)",
        "Transformed outcome (LightGBM)", "T-logit", best_name]
show = list(dict.fromkeys(show))
rows, qb = [], {n: [] for n in show}
for n in show:
    for ix in boot_idx: qb[n].append(qini_auc(test_scores[n][ix], tte[ix], yte[ix]))
base = np.array(qb["Response model (baseline)"])
for n in show:
    q = qini_auc(test_scores[n], tte, yte); b = np.array(qb[n]); d = b - base
    rows.append({"model": n, "qini_auc": q, "ci_lo": np.percentile(b, 2.5), "ci_hi": np.percentile(b, 97.5),
                 "uplift@20%": uplift_at_k(test_scores[n], tte, yte, .2), "uplift@30%": uplift_at_k(test_scores[n], tte, yte, .3),
                 "diff_vs_response": q - qini_auc(test_scores["Response model (baseline)"], tte, yte),
                 "diff_ci_lo": np.percentile(d, 2.5), "diff_ci_hi": np.percentile(d, 97.5)})
tab = pd.DataFrame(rows); tab.to_csv(REPORTS_DIR / "test_model_comparison.csv", index=False)
print(tab.round(5).to_string(index=False))

# ---- incremental-visits (Qini) curves
fig, ax = plt.subplots(figsize=(6, 4)); x = np.arange(1, len(test) + 1) / len(test)
for n, c in [("Response model (baseline)", "#999"), ("S-learner (LightGBM)", "#DD8452"), ("T-learner (LightGBM)", "#55A868"), (best_name, "#C44E52")]:
    ax.plot(x, incremental_curve(test_scores[n], tte, yte) / len(test), label=n, c=c, lw=2 if n == best_name else 1.2)
ax.plot([0, 1], [0, incremental_curve(sel, tte, yte)[-1] / len(test)], "k--", lw=1, label="Random targeting")
ax.set_xlabel("Share of customers contacted (ranked by model)"); ax.set_ylabel("Incremental returning customers\n(per customer in population)")
ax.set_title("Qini curves on held-out test set"); ax.legend(frameon=False, fontsize=8); fig.tight_layout(); fig.savefig(FIG / "02_qini.png"); plt.close(fig)

# ---- model comparison with CIs
fig, ax = plt.subplots(figsize=(6.2, 3.6)); t2 = tab[tab.model != "Random"].iloc[::-1]
ax.errorbar(t2.qini_auc, range(len(t2)), xerr=[t2.qini_auc - t2.ci_lo, t2.ci_hi - t2.qini_auc], fmt="o", c="#C44E52", capsize=3)
ax.set_yticks(range(len(t2))); ax.set_yticklabels(t2.model); ax.axvline(0, c="grey", ls="--")
ax.set_xlabel("Qini AUC (95% bootstrap CI)"); ax.set_title("Which ranking concentrates real uplift?"); fig.tight_layout(); fig.savefig(FIG / "03_model_comparison.png"); plt.close(fig)

# ------------------------------------------------------------------ profit optimisation
def boot_curve(score, cost, margin=MARGIN):
    P = np.array([profit_curve(score[ix], tte[ix], uplift_val[ix], margin, cost, FRACS)[1] for ix in boot_idx])
    return profit_curve(score, tte, uplift_val, margin, cost, FRACS)[1], np.percentile(P, 2.5, 0), np.percentile(P, 97.5, 0)

strategies = {"Contact everyone": None, "Top-k by response model": test_scores["Response model (baseline)"],
              "Top-k by uplift (selected model)": sel, "Random top-k": test_scores["Random"]}
fig, ax = plt.subplots(figsize=(6.6, 4.1)); curves = {}
for (n, sc), c in zip(strategies.items(), ["#4C72B0", "#999999", "#C44E52", "#CCB974"]):
    if sc is None: continue
    p, lo, hi = boot_curve(sc, OFFER_COST); curves[n] = p
    ax.plot(FRACS, p, label=n, c=c, lw=2.2 if "uplift" in n else 1.3)
    if "uplift" in n: ax.fill_between(FRACS, lo, hi, color=c, alpha=0.15)
ca = contact_all_profit(tte, uplift_val, MARGIN, OFFER_COST); ax.axhline(0, c="k", lw=.6)
ax.set_xlabel("Share of customers contacted (budget)"); ax.set_ylabel("Incremental profit per 1,000 customers (\\$)")
ax.set_title(f"Profit vs. budget (margin {MARGIN:.0%}, offer cost \\${OFFER_COST:.2f}, \\${VALUE_PER_VISIT}/returning customer)", fontsize=9)
ax.legend(frameon=False, fontsize=8); fig.tight_layout(); fig.savefig(FIG / "04_profit_vs_budget.png"); plt.close(fig)

# Deployed decision rule: contact iff expected profit > 0. This is NOT tuned on the test set.
def policy_eval(score, margin, cost, boot=False):
    contact = margin * VALUE_PER_VISIT * score - cost > 0
    def one(ix):
        c, t, y = contact[ix], tte[ix], yte[ix]
        if c.sum() < 50 or (t[c] == 1).sum() < 20 or (t[c] == 0).sum() < 20: return 0.0, c.mean()
        d = y[c & (t == 1)].mean() - y[c & (t == 0)].mean()
        return 1000 * c.mean() * (margin * VALUE_PER_VISIT * d - cost), c.mean()
    return (one(np.arange(len(tte))), [one(ix)[0] for ix in boot_idx]) if boot else one(np.arange(len(tte)))

def naive_profit(margin, cost):  # best of "contact everyone" / "contact no one"
    return max(contact_all_profit(tte, uplift_val, margin, cost), 0.0)

(pol_profit, pol_share), pol_boot = policy_eval(sel, MARGIN, OFFER_COST, boot=True)
all_boot = [1000 * (MARGIN * VALUE_PER_VISIT * (yte[ix][tte[ix] == 1].mean() - yte[ix][tte[ix] == 0].mean()) - OFFER_COST) for ix in boot_idx]
gain_boot = np.array(pol_boot) - np.array(all_boot)
resp_rule = test_scores["Response model (baseline)"]
res["base_case"] = {"contact_all_profit": float(ca), "policy_profit": float(pol_profit), "policy_contact_share": float(pol_share),
                    "gain_vs_contact_all": float(pol_profit - ca), "gain_ci": [float(np.percentile(gain_boot, 2.5)), float(np.percentile(gain_boot, 97.5))],
                    "gain_pct_vs_contact_all": float((pol_profit / ca - 1) * 100) if ca > 0 else None,
                    "prob_policy_beats_contact_all": float((gain_boot > 0).mean())}
# best response-ranked profit at same contact share for a fair comparison
f_idx = int(np.argmin(abs(FRACS - pol_share)))
res["base_case"]["response_model_profit_same_budget"] = float(profit_curve(resp_rule, tte, uplift_val, MARGIN, OFFER_COST, FRACS)[1][f_idx])
res["base_case"]["uplift_profit_same_budget"] = float(profit_curve(sel, tte, uplift_val, MARGIN, OFFER_COST, FRACS)[1][f_idx])
print(json.dumps(res["base_case"], indent=1))

# ---- sensitivity grid: where does uplift targeting help, and where is 'contact everyone' fine?
margins, costs = [0.2, 0.3, 0.4, 0.5, 0.6], [0.05, 0.10, 0.20, 0.30, 0.50, 0.75, 1.00]
G = np.zeros((len(margins), len(costs))); S = np.zeros_like(G)
for i, m in enumerate(margins):
    for j, c in enumerate(costs):
        (p, sh) = policy_eval(sel, m, c); G[i, j] = p - naive_profit(m, c); S[i, j] = sh
sens = pd.DataFrame(G, index=[f"{m:.0%}" for m in margins], columns=[f"${c:.2f}" for c in costs]); sens.to_csv(REPORTS_DIR / "sensitivity_gain.csv")
fig, ax = plt.subplots(figsize=(6.4, 3.6)); im = ax.imshow(G, cmap="RdYlGn", aspect="auto", vmin=-abs(G).max(), vmax=abs(G).max())
ax.set_xticks(range(len(costs))); ax.set_xticklabels([c.replace("$","\\$") for c in sens.columns]); ax.set_yticks(range(len(margins))); ax.set_yticklabels(sens.index)
for i in range(len(margins)):
    for j in range(len(costs)): ax.text(j, i, f"{G[i,j]:.0f}\n({S[i,j]:.0%})", ha="center", va="center", fontsize=7)
ax.set_xlabel("Cost per contact"); ax.set_ylabel("Gross margin"); fig.colorbar(im, label="\\$ per 1,000 customers")
ax.set_title("Gain of uplift policy over best naive option\n(cell: \\$ gain per 1,000 customers; share contacted)", fontsize=9)
fig.tight_layout(); fig.savefig(FIG / "05_sensitivity.png"); plt.close(fig)
res["sensitivity_gain"] = sens.round(1).to_dict()

# ------------------------------------------------------------------ explainability: who are the persuadables?
dec = pd.qcut(pd.Series(sel).rank(method="first"), 10, labels=False)  # 9 = highest predicted uplift
d_rows = []
for k in range(9, -1, -1):
    m = dec.values == k; t_, y_ = tte[m], yte[m]
    d = y_[t_ == 1].mean() - y_[t_ == 0].mean()
    se = np.sqrt(y_[t_ == 1].var() / (t_ == 1).sum() + y_[t_ == 0].var() / (t_ == 0).sum())
    d_rows.append({"decile (1=highest predicted)": 10 - k, "pred_uplift": sel[m].mean(), "actual_uplift": d, "ci95": 1.96 * se})
dtab = pd.DataFrame(d_rows); dtab.to_csv(REPORTS_DIR / "decile_calibration.csv", index=False)
fig, ax = plt.subplots(figsize=(6, 3.6)); ax.bar(dtab.iloc[:, 0] - .2, dtab.pred_uplift, .4, label="Predicted uplift", color="#8172B3")
ax.bar(dtab.iloc[:, 0] + .2, dtab.actual_uplift, .4, yerr=dtab.ci95, label="Actual uplift (treated - control, 95% CI)", color="#C44E52", capsize=2)
ax.axhline(0, c="k", lw=.6); ax.set_xlabel("Decile of predicted uplift (1 = most persuadable)"); ax.set_ylabel("Change in visit probability")
ax.set_xticks(range(1, 11)); ax.legend(frameon=False, fontsize=8); ax.set_title("Do high predicted-uplift customers actually respond more?")
fig.tight_layout(); fig.savefig(FIG / "06_decile_calibration.png"); plt.close(fig)
res["share_predicted_negative_uplift"] = float((sel < 0).mean())
res["decile_actual_uplift"] = dtab.actual_uplift.round(4).tolist()

sur = DecisionTreeRegressor(max_depth=3, min_samples_leaf=1500, random_state=0).fit(Xtr, fitted[best_name].predict(Xtr))
rules = export_text(sur, feature_names=list(Xtr.columns)); (REPORTS_DIR / "persuadables_rules.txt").write_text(rules)
if hasattr(fitted[best_name], "interaction_effects"):
    ie = pd.Series(fitted[best_name].interaction_effects()).sort_values()
    fig, ax = plt.subplots(figsize=(5.5, 4)); ax.barh(ie.index, ie.values, color=np.where(ie.values > 0, "#55A868", "#C44E52"))
    ax.set_title("What makes a customer more persuadable?\n(standardised email x feature interaction, log-odds)"); fig.tight_layout(); fig.savefig(FIG / "07_drivers.png"); plt.close(fig)
    res["top_drivers"] = ie.round(4).to_dict()

# ------------------------------------------------------------------ production artifact (refit on ALL data; evaluation above used train-only fits)
prod = type(fitted[best_name])(**({"C": fitted[best_name].C} if hasattr(fitted[best_name], "C") else {}))
Xall, yall, tall = build_features(df), df.visit.values, df.treatment.values
prod.fit(Xall, yall, tall)
bundle = {"model": prod, "feature_columns": list(Xall.columns), "model_name": best_name, "value_per_visit": VALUE_PER_VISIT,
          "margin": MARGIN, "offer_cost": OFFER_COST, "holdout_rate": HOLDOUT_RATE, "version": "1.0.0",
          "reference_uplift_by_decile": dtab.actual_uplift.tolist()}
joblib.dump(bundle, MODELS_DIR / "uplift_bundle.joblib")
ref = train.sample(10000, random_state=0).drop(columns=["segment", "customer_id"]); ref["uplift_score"] = fitted[best_name].predict(build_features(ref)); ref.to_csv(REPORTS_DIR / "reference_sample.csv", index=False)
pd.DataFrame({"treatment": tte, "visit": yte, "spend": ste, **{f"score_{i}": v for i, v in enumerate([sel])}, "uplift_score": sel,
              "response_score": resp_rule}).to_csv(REPORTS_DIR / "test_scores.csv", index=False)
res["n_train"], res["n_test"] = len(train), len(test)
res["assumptions"] = {"margin": MARGIN, "offer_cost": OFFER_COST, "value_per_visit": VALUE_PER_VISIT}
# Robustness check against REAL spend (noisy: only ~1% of customers buy), independent of the $10/visit assumption
_c = MARGIN * VALUE_PER_VISIT * sel - OFFER_COST > 0
_d = lambda ix: ste[ix][_c[ix] & (tte[ix] == 1)].mean() - ste[ix][_c[ix] & (tte[ix] == 0)].mean()
_all = np.arange(len(tte)); _b = [1000 * _c[ix].mean() * (MARGIN * _d(ix) - OFFER_COST) for ix in boot_idx]
res["spend_check"] = {"policy_incremental_profit_per_1000": float(1000 * _c.mean() * (MARGIN * _d(_all) - OFFER_COST)),
                      "ci": [float(np.percentile(_b, 2.5)), float(np.percentile(_b, 97.5))],
                      "contact_all_profit_per_1000": float(contact_all_profit(tte, ste, MARGIN, OFFER_COST))}
(REPORTS_DIR / "metrics.json").write_text(json.dumps(res, indent=1, default=float))

# ------------------------------------------------------------------ MLflow
try:
    import mlflow
    mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'mlflow.db'}"); mlflow.set_experiment("uplift-retention")
    with mlflow.start_run(run_name=f"final-{best_name}"):
        mlflow.log_params({"selected_model": best_name, "margin": MARGIN, "offer_cost": OFFER_COST, "value_per_visit": VALUE_PER_VISIT, "seed": SEED})
        mlflow.log_metrics({"test_qini_auc": float(tab.set_index("model").loc[best_name, "qini_auc"]), "policy_profit_per_1000": float(pol_profit),
                            "contact_all_profit_per_1000": float(ca), "gain_vs_contact_all": float(pol_profit - ca), "max_abs_smd": res["max_abs_smd"]})
        mlflow.log_artifacts(str(REPORTS_DIR)); mlflow.log_artifact(str(MODELS_DIR / "uplift_bundle.joblib"))
except Exception as e:
    print("MLflow logging skipped:", e)
print("DONE")
