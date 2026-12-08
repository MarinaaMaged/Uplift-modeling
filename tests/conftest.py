import sys
from pathlib import Path
import joblib, pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


@pytest.fixture(scope="session")
def bundle_path(tmp_path_factory):
    """Train a small model on a subsample so API tests do not depend on a prior full training run."""
    from src.data import load_raw, build_features
    from src.uplift import SLogit
    df = load_raw().sample(8000, random_state=0); X = build_features(df)
    m = SLogit(0.01).fit(X, df.visit.values, df.treatment.values)
    p = tmp_path_factory.mktemp("m") / "bundle.joblib"
    joblib.dump({"model": m, "feature_columns": list(X.columns), "model_name": "S-logit test", "value_per_visit": 10,
                 "margin": 0.4, "offer_cost": 0.2, "holdout_rate": 0.05, "version": "test"}, p)
    return p
