"""Uplift learners (implemented from scratch on LightGBM so the deployed artifact has no heavy dependencies)."""
import numpy as np
from lightgbm import LGBMClassifier, LGBMRegressor

CLF_PARAMS = dict(n_estimators=150, learning_rate=0.03, num_leaves=6, min_child_samples=300,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=20.0,
                  random_state=42, verbose=-1, n_jobs=4)


def _clf(**kw):
    return LGBMClassifier(**{**CLF_PARAMS, **kw})


def _reg(**kw):
    return LGBMRegressor(**{**CLF_PARAMS, **kw})


class ResponseBaseline:
    """What a normal 'who will respond / who is at risk' model does: ignores treatment, ranks by P(outcome)."""
    name = "Response model (baseline)"

    def __init__(self, **kw): self.kw = kw

    def fit(self, X, y, t):
        self.m = _clf(**self.kw).fit(X, y); return self

    def predict(self, X): return self.m.predict_proba(X)[:, 1]


class SLearner:
    name = "S-learner"

    def __init__(self, **kw): self.kw = kw

    def fit(self, X, y, t):
        Xs = X.copy(); Xs["__t"] = np.asarray(t)
        self.m = _clf(**self.kw).fit(Xs, y); self.cols = list(Xs.columns); return self

    def predict(self, X):
        X1, X0 = X.copy(), X.copy(); X1["__t"] = 1; X0["__t"] = 0
        return self.m.predict_proba(X1[self.cols])[:, 1] - self.m.predict_proba(X0[self.cols])[:, 1]


class TLearner:
    name = "T-learner"

    def __init__(self, **kw): self.kw = kw

    def fit(self, X, y, t):
        t = np.asarray(t); y = np.asarray(y)
        self.m1 = _clf(**self.kw).fit(X[t == 1], y[t == 1])
        self.m0 = _clf(**self.kw).fit(X[t == 0], y[t == 0]); return self

    def predict(self, X): return self.m1.predict_proba(X)[:, 1] - self.m0.predict_proba(X)[:, 1]


class XLearner:
    name = "X-learner"

    def __init__(self, **kw): self.kw = kw

    def fit(self, X, y, t):
        t = np.asarray(t); y = np.asarray(y).astype(float)
        X1, X0, y1, y0 = X[t == 1], X[t == 0], y[t == 1], y[t == 0]
        self.m1 = _clf(**self.kw).fit(X1, y1); self.m0 = _clf(**self.kw).fit(X0, y0)
        d1 = y1 - self.m0.predict_proba(X1)[:, 1]        # imputed effect for treated
        d0 = self.m1.predict_proba(X0)[:, 1] - y0        # imputed effect for controls
        self.tau1 = _reg(**self.kw).fit(X1, d1); self.tau0 = _reg(**self.kw).fit(X0, d0)
        self.g = t.mean()                                  # known propensity (randomized experiment)
        return self

    def predict(self, X): return self.g * self.tau0.predict(X) + (1 - self.g) * self.tau1.predict(X)


class TransformedOutcome:
    """Regress the transformed outcome Y*(t-e)/(e(1-e)); unbiased for the effect when treatment is randomized."""
    name = "Transformed-outcome"

    def __init__(self, **kw): self.kw = kw

    def fit(self, X, y, t):
        t = np.asarray(t); y = np.asarray(y).astype(float); e = t.mean()
        self.m = _reg(**self.kw).fit(X, y * (t - e) / (e * (1 - e))); return self

    def predict(self, X): return self.m.predict(X)


class RandomScore:
    name = "Random targeting"

    def fit(self, X, y, t): self.rng = np.random.default_rng(0); return self

    def predict(self, X): return self.rng.random(len(X))


LEARNERS = {"S-learner": SLearner, "T-learner": TLearner, "X-learner": XLearner,
            "Transformed-outcome": TransformedOutcome}


# ---------------- Regularised linear learners (numpy-based, tiny, fast, interpretable) ----------------
from sklearn.linear_model import LogisticRegression


class SLogit:
    """S-learner with treatment x feature interactions in an L2-regularised logistic regression.
    uplift(x) = P(y=1 | x, t=1) - P(y=1 | x, t=0). Strong regularisation matters: the signal is weak."""
    name = "S-logit (interactions)"

    def __init__(self, C=0.01): self.C = C

    def _design(self, X, t):
        Xs = (np.asarray(X, dtype=float) - self.mu) / self.sd
        tt = np.full((len(Xs), 1), float(t)) if np.isscalar(t) else np.asarray(t, dtype=float).reshape(-1, 1)
        return np.hstack([Xs, Xs * tt, tt])

    def fit(self, X, y, t):
        Xv = np.asarray(X, dtype=float)
        self.mu, self.sd = Xv.mean(0), Xv.std(0) + 1e-9
        self.cols = list(getattr(X, "columns", range(Xv.shape[1])))
        self.m = LogisticRegression(C=self.C, max_iter=2000).fit(self._design(Xv, np.asarray(t)), np.asarray(y))
        return self

    def predict(self, X):
        return self.m.predict_proba(self._design(X, 1))[:, 1] - self.m.predict_proba(self._design(X, 0))[:, 1]

    def interaction_effects(self):
        """Standardised treatment-interaction coefficients: how each feature shifts the email effect (log-odds)."""
        k = len(self.cols)
        return dict(zip(self.cols, self.m.coef_[0][k:2 * k]))


class TLogit:
    name = "T-logit"

    def __init__(self, C=0.05): self.C = C

    def fit(self, X, y, t):
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        t = np.asarray(t); y = np.asarray(y)
        mk = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=self.C, max_iter=2000))
        self.m1 = mk().fit(X[t == 1], y[t == 1]); self.m0 = mk().fit(X[t == 0], y[t == 0]); return self

    def predict(self, X): return self.m1.predict_proba(X)[:, 1] - self.m0.predict_proba(X)[:, 1]
