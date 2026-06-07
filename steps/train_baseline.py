from typing import Any

from zenml import step
from zenml.logger import get_logger

logger = get_logger(__name__)


@step
def train_last_lactate_baseline(train_rows: list[dict[str, Any]]) -> float:
    if not train_rows:
        raise ValueError("Cannot train baseline with an empty training set.")

    # "Training" is only the fallback value used when history has no lactate.
    train_targets = [_target_value(row) for row in train_rows]
    fallback_mean = sum(train_targets) / len(train_targets)

    logger.info("Fallback mean from train: %.4f", fallback_mean)
    return fallback_mean


def _target_value(row: dict[str, Any]) -> float:
    return float(row["target"]["value"])
