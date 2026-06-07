import json
from pathlib import Path
from typing import Any

from zenml import step
from zenml.logger import get_logger

logger = get_logger(__name__)


@step
def load_lactate_dataset(input_path: str) -> list[dict[str, Any]]:
    path = Path(input_path)
    rows: list[dict[str, Any]] = []

    # Input is JSONL: one encounter example per non-empty line.
    with path.open() as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))

    if not rows:
        raise ValueError(f"No rows loaded from {path}")

    logger.info("Loaded %s lactate rows from %s", len(rows), path)
    logger.info("First target value: %s", float(rows[0]["target"]["value"]))
    return rows
