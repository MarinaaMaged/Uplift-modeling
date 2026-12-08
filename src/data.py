import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from .config import DATA_PATH, SEED, TEST_SIZE

ZIP_CATS = ["Rural", "Surburban", "Urban"]          # (sic) spelling comes from the original dataset
CHANNEL_CATS = ["Phone", "Web", "Multichannel"]
HISTORY_BINS = [-np.inf, 100, 200, 350, 500, 750, 1000, np.inf]


def load_raw(path=DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["treatment"] = (df["segment"] != "No E-Mail").astype(int)   # any email vs. no email
    df["customer_id"] = np.arange(len(df))
    return df


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Deterministic feature builder shared by training and the API (fixed columns, no fitted state)."""
    X = pd.DataFrame(index=df.index)
    X["recency"] = df["recency"].astype(float)
    X["history"] = df["history"].astype(float)
    X["log_history"] = np.log1p(df["history"].astype(float))
    X["history_bucket"] = pd.cut(df["history"], HISTORY_BINS, labels=False).astype(float)
    X["history_per_recency"] = df["history"] / df["recency"].clip(lower=1)
    X["mens"] = df["mens"].astype(float)
    X["womens"] = df["womens"].astype(float)
    X["newbie"] = df["newbie"].astype(float)
    for z in ZIP_CATS:
        X[f"zip_{z}"] = (df["zip_code"] == z).astype(float)
    for c in CHANNEL_CATS:
        X[f"channel_{c}"] = (df["channel"] == c).astype(float)
    return X


def split(df: pd.DataFrame):
    """Stratify on treatment x outcome so both splits keep the same treatment ratio and visit rate."""
    strat = df["treatment"] * 2 + df["visit"]
    tr, te = train_test_split(df.index, test_size=TEST_SIZE, stratify=strat, random_state=SEED)
    return df.loc[tr].reset_index(drop=True), df.loc[te].reset_index(drop=True)
