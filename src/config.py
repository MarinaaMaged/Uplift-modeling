"""Business assumptions and global settings. Change them here; everything downstream reads from this file."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "hillstrom.csv"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"

SEED = 42
TEST_SIZE = 0.30
HOLDOUT_RATE = 0.05          # share of customers that are NEVER contacted in production (permanent control)

# ---- Business assumptions (stated openly in the README, varied in the sensitivity analysis) ----
MARGIN = 0.40                # gross margin on incremental spend
OFFER_COST = 0.20            # all-in cost of one contact (message + expected incentive), in $
