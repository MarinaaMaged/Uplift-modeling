import json, sys
from pathlib import Path
import joblib, numpy as np, pandas as pd, streamlit as st

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from src.config import MODELS_DIR, REPORTS_DIR
from src.data import build_features
from src.decision import decide, expected_profit, is_holdout
from src.evaluate import profit_curve, contact_all_profit

st.set_page_config(page_title="Uplift Retention Targeting", layout="wide")
st.title("Who should we contact? Uplift-based retention targeting")
st.caption("Ranks customers by the *incremental* effect of contacting them, not by churn risk, and optimises expected profit.")

bundle = joblib.load(MODELS_DIR / "uplift_bundle.joblib")
scores = pd.read_csv(REPORTS_DIR / "test_scores.csv"); metrics = json.loads((REPORTS_DIR / "metrics.json").read_text())

st.sidebar.header("Business assumptions")
margin = st.sidebar.slider("Gross margin", 0.10, 0.80, float(bundle["margin"]), 0.05)
cost = st.sidebar.slider("Cost per contact ($)", 0.02, 1.50, float(bundle["offer_cost"]), 0.02)
value = st.sidebar.slider("Value of one returning customer ($)", 2, 30, int(bundle["value_per_visit"]))
budget = st.sidebar.slider("Max share of customers to contact", 0.05, 1.0, 1.0, 0.05)

tab1, tab2, tab3 = st.tabs(["What-if profit", "Score a customer", "Evidence & monitoring"])

with tab1:
    t, y = scores.treatment.values, scores.visit.values * value
    fr = np.linspace(0.02, 1.0, 50)
    curves = pd.DataFrame({"Uplift model": profit_curve(scores.uplift_score, t, y, margin, cost, fr)[1],
                           "Response model (baseline)": profit_curve(scores.response_score, t, y, margin, cost, fr)[1]}, index=fr)
    all_p = contact_all_profit(t, y, margin, cost)
    rule = (margin * value * scores.uplift_score - cost) > 0
    n_sel = min(rule.mean(), budget)
    order = np.argsort(-scores.uplift_score.values)[: int(n_sel * len(scores))]
    pol = np.nan
    if len(order):
        tt, yy = t[order], y[order]
        if (tt == 1).sum() > 20 and (tt == 0).sum() > 20:
            pol = 1000 * n_sel * (margin * (yy[tt == 1].mean() - yy[tt == 0].mean()) / value * value - cost)
    c1, c2, c3 = st.columns(3)
    c1.metric("Contact everyone", f"${all_p:,.0f} / 1,000")
    c2.metric("Uplift policy (within budget)", f"${pol:,.0f} / 1,000" if not np.isnan(pol) else ("$0 / 1,000" if n_sel == 0 else "n/a"), f"{n_sel:.0%} contacted" if n_sel else "contact no one")
    c3.metric("Break-even uplift", f"{cost / (margin * value):.1%}", help="A customer is worth contacting only if the offer raises their return probability by more than this.")
    st.line_chart(curves, y_label="Incremental profit per 1,000 customers ($)", x_label="Share of customers contacted")
    st.caption("Evaluated on held-out customers using actual treated-vs-control outcomes (not on predictions).")

with tab2:
    st.write("Enter a customer and see the decision the API would return.")
    a, b, c = st.columns(3)
    recency = a.slider("Months since last purchase", 1, 12, 4); history = a.number_input("Past-year spend ($)", 0.0, 5000.0, 250.0)
    mens = b.selectbox("Bought men's items", [0, 1], index=1); womens = b.selectbox("Bought women's items", [0, 1], index=0)
    newbie = c.selectbox("New customer", [0, 1]); zip_code = c.selectbox("Area", ["Rural", "Surburban", "Urban"], index=2)
    channel = a.selectbox("Channel", ["Phone", "Web", "Multichannel"], index=1); cid = b.text_input("Customer id", "12345")
    X = build_features(pd.DataFrame([dict(recency=recency, history=history, mens=mens, womens=womens, newbie=newbie, zip_code=zip_code, channel=channel)]))
    u = float(bundle["model"].predict(X[bundle["feature_columns"]])[0]); ho = is_holdout(cid, bundle["holdout_rate"])
    st.metric("Predicted uplift in return probability", f"{u:+.1%}")
    st.metric("Expected profit of contacting", f"${expected_profit(u, margin, value, cost):+.2f}")
    if ho:
        st.info("This customer is in the permanent holdout (never contacted).")
    else:
        decision = decide(u, margin, value, cost, ho)
    st.success(f"Decision: **{decision}**")
with tab3:
    bc = metrics["base_case"]
    st.write(f"**Base case** (margin {metrics['assumptions']['margin']:.0%}, cost ${metrics['assumptions']['offer_cost']:.2f}): "
             f"uplift policy ${bc['policy_profit']:.0f} vs contact-everyone ${bc['contact_all_profit']:.0f} per 1,000 customers; "
             f"95% CI of the gain [{bc['gain_ci'][0]:.0f}, {bc['gain_ci'][1]:.0f}].")
    for img in ["02_qini", "03_model_comparison", "06_decile_calibration", "05_sensitivity", "07_drivers"]:
        p = REPORTS_DIR / "figures" / f"{img}.png"
        if p.exists(): st.image(str(p), width=560)
    m = REPORTS_DIR / "monitoring" / "monitoring_timeline.png"
    if m.exists(): st.subheader("Monitoring replay with injected drift"); st.image(str(m))
