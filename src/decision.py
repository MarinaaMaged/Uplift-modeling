"""Decision logic shared by the API, the dashboard and the monitoring simulation."""
import hashlib
from .config import HOLDOUT_RATE


def is_holdout(customer_id, rate: float = HOLDOUT_RATE) -> bool:
    """Deterministic permanent control group: the same customer is ALWAYS in or out of the holdout,
    no matter what the model says. This is the only way to keep measuring real uplift after launch."""
    h = int(hashlib.md5(str(customer_id).encode()).hexdigest(), 16) % 10_000
    return h < rate * 10_000


def expected_profit(uplift: float, margin: float, value_per_visit: float, cost: float) -> float:
    return margin * value_per_visit * uplift - cost


def decide(uplift: float, margin: float, value_per_visit: float, cost: float, holdout: bool) -> str:
    if holdout:
        return "holdout_control"            # never contacted, regardless of score
    return "contact" if expected_profit(uplift, margin, value_per_visit, cost) > 0 else "do_not_contact"
