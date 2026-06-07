import random
from collections import defaultdict
from typing import Annotated, Any

from zenml import step
from zenml.logger import get_logger

logger = get_logger(__name__)


@step
def split_dataset_by_hadm_id(
    rows: list[dict[str, Any]],
    test_ratio: float,
    seed: int,
) -> tuple[
    Annotated[list[dict[str, Any]], "train_rows"],
    Annotated[list[dict[str, Any]], "test_rows"],
]:
    by_hadm: dict[Any, list[dict[str, Any]]] = defaultdict(list)

    # Keep all rows from the same admission in the same split.
    for row in rows:
        by_hadm[row["hadm_id"]].append(row)

    hadm_ids = list(by_hadm.keys())
    if len(hadm_ids) < 2:
        raise ValueError("At least two admissions are required to create a train/test split.")

    rng = random.Random(seed)
    rng.shuffle(hadm_ids)

    n_test = max(1, int(len(hadm_ids) * test_ratio))
    n_test = min(n_test, len(hadm_ids) - 1)
    test_hadm_ids = set(hadm_ids[:n_test])

    train_rows = []
    test_rows = []

    # Expand admission groups back into row-level train/test datasets.
    for hadm_id, group in by_hadm.items():
        if hadm_id in test_hadm_ids:
            test_rows.extend(group)
        else:
            train_rows.extend(group)

    logger.info("Train rows: %s", len(train_rows))
    logger.info("Test rows: %s", len(test_rows))
    logger.info("Train admissions: %s", len({row["hadm_id"] for row in train_rows}))
    logger.info("Test admissions: %s", len({row["hadm_id"] for row in test_rows}))

    return train_rows, test_rows
