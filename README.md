# Uplift-Based Retention Targeting: who should we contact?

> **One-line result:** On 64,000 randomized customers, ranking by *incremental effect* instead of response risk lifted incremental profit from **$44 to $68 per 1,000 customers (+56%)** while contacting only **52%** of them. At the same 52% budget, the uplift ranking earns about **2x** what a response-risk ranking earns ($70 vs $34). The gain is promising but not conclusive: the 95% bootstrap CI of the gain is **[-$0.4, +$48]** (details and caveats below).

## 1. Business problem
Retention and reactivation offers cost money. A normal "who will respond / who might leave" model sends offers to people who would have come back anyway. The decision that matters is **who comes back *because* we contacted them**:

`uplift(x) = P(returns | contacted, x) - P(returns | not contacted, x)`

**Stakeholder:** CRM / retention manager. **Decision:** who receives the offer this month. **Constraint:** budget and cost per contact. **Success metric:** incremental profit (not accuracy, not AUC).

| Assumption | Value | Where it comes from |
|---|---|---|
| Outcome | customer visits the site within 2 weeks (a "returning customer") | Hillstrom `visit` |
| Value of an extra returning customer | **$10** | data: incremental spend / incremental visit = $10.14 |
| Gross margin | 40% | assumed, varied in sensitivity analysis |
| Cost per contact | $0.20 | assumed, varied in sensitivity analysis |
| => break-even uplift | **5.0 pts** | 0.20 / (0.40 x 10). Contact a customer only if the offer lifts return probability by more than this |

I fixed these base-case numbers before looking at profit results. The sensitivity grid shows what happens under other values.

**Honest framing:** Hillstrom is an email-marketing experiment (randomized: men's email / women's email / no email), not literal churn data. I treat it as a reactivation-offer problem, with "any email" as treatment, "no email" as control and `visit` as the outcome. Telco-style churn datasets have no control group, so true uplift cannot be estimated from them.

## 2. Data checks (Day 1)
* **Randomization holds:** max standardized mean difference across all features is **0.016** (threshold 0.1). See `reports/figures/01_balance.png`.
* **Average effect exists:** email raises visit rate from 10.6% to 16.7%, **+6.1 pts (95% CI 5.4 to 6.7)**. Spend rises by $0.62 per customer (95% CI 0.36 to 0.87).

## 3. Method
1. Stratified 70/30 split (on treatment x outcome); **test set touched once**.
2. **Model selection by 3x repeated 5-fold CV on the train set only**, using Qini AUC. The rule "best cross-validated uplift learner" was fixed in advance.
3. Learners (all implemented from scratch on LightGBM / logistic regression): S-learner, T-learner, X-learner, transformed-outcome, regularised interaction logistic regression, plus the **response-model baseline** and **random** targeting.
4. Evaluation by group (treated vs control in the top-k): Qini curve / AUC, uplift@k, decile calibration, with **bootstrap CIs (300 resamples)**.
5. Profit: `profit(k) = k x 1000 x (margin x value x observed_uplift_in_top_k - cost)` computed from **actual outcomes**, never from predictions. The deployed rule is "contact iff expected profit > 0", **not tuned on the test set**.

## 4. Results (held-out test set, n = 19,200)

**Which ranking concentrates real uplift?** (Qini AUC, higher is better, 95% bootstrap CI)

| Model | CV Qini (train) | Test Qini AUC | Diff vs response model (95% CI) |
|---|---|---|---|
| **S-logit (interactions), selected** | **0.0040** | 0.0057 [0.0027, 0.0082] | **+0.0035 [+0.0005, +0.0060]** |
| T-logit | 0.0038 | 0.0063 [0.0035, 0.0090] | +0.0040 [+0.0009, +0.0071] |
| S-learner (LightGBM) | 0.0032 | 0.0057 [0.0029, 0.0082] | +0.0035 [+0.0007, +0.0058] |
| X-learner (LightGBM) | 0.0018 | 0.0056 [0.0030, 0.0084] | +0.0034 [+0.0001, +0.0066] |
| T-learner (LightGBM) | 0.0018 | 0.0049 [0.0024, 0.0077] | +0.0027 [-0.0005, +0.0057] |
| Transformed outcome (LGBM) | 0.0013 | 0.0043 [0.0018, 0.0069] | +0.0020 [-0.0007, +0.0053] |
| Response model (baseline) | 0.0024 | 0.0022 [-0.0008, 0.0047] | n/a |
| Random | 0.0003 | -0.0018 [-0.0046, 0.0014] | n/a |

* Uplift rankers beat the response ranker; the response model's Qini CI includes zero (it ranks by risk, not by effect).
* **Differences among the uplift learners are within noise.** T-logit scored slightly higher on test than the selected model; I kept the model chosen by the pre-specified CV rule rather than switching after seeing test results.
* **A heavily regularised, simple model beat gradient boosting in CV.** With a weak signal (a few percentage points), flexible models fit noise.

**Profit (base case, per 1,000 customers):**

| Strategy | Profit |
|---|---|
| Contact everyone | $43.9 |
| Response-model ranking, same 52% budget | $33.6 |
| **Uplift policy (contact iff expected profit > 0, 52% contacted)** | **$68.5** |
| Gain over contact-everyone | **+$24.5 (95% CI [-0.4, +47.9]; bootstrap P(gain > 0) = 97%)** |

Robustness check on **real spend** (independent of the $10/visit assumption): policy $36 vs contact-everyone $20 per 1,000, same direction, but the CI is very wide (-98 to +158) because only ~1% of customers buy. I do not claim this confirms the profit gain.

**Where does targeting matter? (sensitivity, gain in $/1,000 over the best of "contact everyone / contact nobody")**
Gains are concentrated where cost per contact sits near the break-even point (e.g. margin 50%, cost $0.30: +$41; margin 40%, cost $0.20: +$25). When contact is very cheap relative to value, "contact everyone" is fine (gain about 0). When it is very expensive, nobody is worth contacting. See `reports/figures/05_sensitivity.png`.

**Sanity check, decile calibration:** top predicted-uplift decile shows an actual uplift of **10.8 pts**, versus 3.2 to 4.4 pts in the bottom half. The middle deciles are noisy and not perfectly monotone (95% CI about +/-3 pts each), so use the ranking for coarse segmentation, not fine ordering.

**Who are the persuadables?** Customers who bought women's merchandise (strongest positive interaction) and new customers respond more to contact; rural and multichannel customers respond less (`reports/figures/07_drivers.png`, `reports/persuadables_rules.txt`). **No customer has negative predicted uplift** and every decile has positive actual uplift, so there are no "sleeping dogs" in this dataset. The value comes from *not wasting* contacts on low-effect customers.

## 5. Production system
```
 customer features --> FastAPI /score ----> uplift model (S-logit) ----> expected profit = margin*value*uplift - cost
                            |                                                   |
                            |                     permanent holdout (hash of customer_id, 5%) --> never contacted
                            v                                                   v
                     SQLite prediction log  <------------------------  decision: contact / do_not_contact / holdout_control
                            |
                            v
              monitoring/simulate.py: PSI + Evidently drift, realized uplift vs holdout, retrain alert
```
* `api/main.py`: `/health`, `/model_info`, `/score`, `/score_batch`, input validation (pydantic), every prediction logged.
* `app/dashboard.py`: Streamlit what-if dashboard (sliders for margin, cost, value, budget; single-customer scorer; evidence).
* MLflow tracking (`sqlite:///mlflow.db`), Dockerfile, GitHub Actions CI, 12 pytest tests (evaluation maths verified on synthetic data with known uplift; API; holdout logic).

## 6. Monitoring (simulated replay with injected drift)
Held-out customers are replayed in 4 weekly batches. Weeks 3 to 4 inject (a) population shift (recency +4 months, history x0.6) and (b) effect decay (70% of treatment labels made independent of outcomes).

| Week | Realized uplift (95% CI) | Recency PSI | Alerts |
|---|---|---|---|
| 1 | 0.073 +/- 0.029 | 0.00 | none |
| 2 | 0.072 +/- 0.028 | 0.00 | none |
| 3 | 0.018 +/- 0.033 | 2.79 | DATA DRIFT, **RETRAIN** |
| 4 | 0.035 +/- 0.032 | 2.80 | DATA DRIFT, **RETRAIN** |

* **Feature drift fired while the score barely moved** (score PSI about 0.04): monitoring scores alone would have missed it.
* The **permanent holdout** is what makes the performance alert possible: without a control group, realized uplift cannot be measured after launch.
* The stricter alert "realized uplift confidently below break-even" did **not** fire with weekly batches of ~2,500 contacted customers (too little power). `reports/monitoring/holdout_power.csv` shows the sizing: a 5% holdout can detect a ~2-pt uplift change at 100k customers/month, but only ~4.6 pts at 20k/month.
* In the replay, the experiment's original control arm stands in for the production holdout.

## 7. Limitations (read before quoting any number)
* The gain over "contact everyone" has a CI touching zero at the base case. It is a **promising, not conclusive** result.
* Costs, margin and the $10 value are assumptions. The sensitivity grid is the honest answer to "what if they're wrong?"
* Outcome is a 2-week visit in a marketing experiment, not literal churn. One dataset, one split; effects are small.
* "Any email" merges two arms. Men's and women's emails behave very differently (for men-only buyers: 10.0% return with no email, 16.9% with the men's email, 11.1% with the women's email). A first per-arm policy attempt did **not** beat the simple "always send the men's email" baseline at base-case costs, so next-best-offer targeting needs more careful work.
* The production model is refit on all data after evaluation; reported metrics come from train-only fits.
* Monitoring is a replay simulation, not live traffic. The Docker image and public deployment were **not** built or tested in my environment (no Docker available); the API was verified with pytest and a live uvicorn smoke test.

## 8. Run it
```bash
pip install -r requirements.txt
python src/train.py            # CV selection, test evaluation, figures, model bundle, MLflow log
python monitoring/simulate.py  # drift replay + alerts + Evidently HTML reports
pytest -q
uvicorn api.main:app --reload  # http://localhost:8000/docs
streamlit run app/dashboard.py
docker build -t uplift-api . && docker run -p 8000:8000 uplift-api
```
Data: Kevin Hillstrom's MineThatData E-Mail Analytics challenge dataset (included in `data/`).

## 9. Interview pitch
"Most retention models rank customers by churn risk, which spends offers on people who would have stayed anyway. I used a randomized experiment to model the *incremental* effect of contacting each customer, picked the learner by cross-validation, and found that a simple regularised model beat gradient boosting because the signal is weak. I turned scores into a profit-maximising contact rule, quantified uncertainty with bootstrap CIs (the gain over contacting everyone is +56%, with a CI that touches zero), and shipped it behind an API with a permanent 5% holdout so realized uplift stays measurable. In a drift replay, the holdout and PSI monitors caught both the population shift and the collapse in effect."
