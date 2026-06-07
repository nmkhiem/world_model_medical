import csv
import json
import re
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from zenml import step
from zenml.logger import get_logger


LACTATE_ITEMID = "50813"
logger = get_logger(__name__)


@step
def load_lactate_samples(input_path: str) -> list[dict[str, Any]]:
    path = Path(input_path)
    rows: list[dict[str, Any]] = []

    # Input is JSONL: one Lactate prediction sample per non-empty line.
    with path.open() as f:
        for line_number, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at line {line_number}: {path}") from exc

    if not rows:
        raise ValueError(f"No rows loaded from {path}")

    logger.info("Loaded %s Lactate samples from %s", len(rows), path)
    return rows


@step
def build_lactate_feature_rows(
    samples: list[dict[str, Any]],
    action_window_hours: float,
    action_names: list[str],
) -> list[dict[str, Any]]:
    feature_rows = [
        _sample_to_feature_row(
            sample=sample,
            action_window_hours=action_window_hours,
            action_names=action_names,
        )
        for sample in samples
    ]

    logger.info("Built %s Lactate feature rows", len(feature_rows))
    return feature_rows


@step
def save_lactate_feature_table(feature_rows: list[dict[str, Any]], output_path: str) -> str:
    if not feature_rows:
        raise ValueError("Cannot save an empty feature table.")

    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(feature_rows[0].keys())

    with output_file.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(feature_rows)

    logger.info("Saved Lactate feature table to %s", output_file)
    return str(output_file)


@step
def summarize_lactate_feature_table(
    feature_rows: list[dict[str, Any]],
    action_names: list[str],
) -> dict[str, Any]:
    action_columns = [_action_column_name(name) for name in action_names]
    summary = {
        "n_rows": len(feature_rows),
        "missing_last_lactate": sum(
            row["last_lactate"] is None for row in feature_rows
        ),
        "action_flag_sums": {
            column: sum(int(row[column]) for row in feature_rows)
            for column in action_columns
        },
    }

    logger.info("Feature rows: %s", summary["n_rows"])
    logger.info("Missing last_lactate: %s", summary["missing_last_lactate"])
    return summary


def _sample_to_feature_row(
    sample: dict[str, Any],
    action_window_hours: float,
    action_names: list[str],
) -> dict[str, Any]:
    _validate_sample_contract(sample)

    target_time = _parse_time(sample["target_time"])
    history = sample["history"]

    last_lactate, last_lactate_time, num_lactate_history = _extract_lactate_history(
        history=history,
    )
    action_flags = _extract_action_flags(
        history=history,
        target_time=target_time,
        action_window_hours=action_window_hours,
        action_names=action_names,
    )

    if last_lactate_time is None:
        time_since_last_lactate_hours = None
    else:
        time_since_last_lactate_hours = (
            target_time - last_lactate_time
        ).total_seconds() / 3600

    row: dict[str, Any] = {
        "subject_id": sample.get("subject_id"),
        "hadm_id": sample.get("hadm_id"),
        "target_time": sample["target_time"],
        "last_lactate": last_lactate,
        "time_since_last_lactate_hours": time_since_last_lactate_hours,
        "num_lactate_history": num_lactate_history,
    }
    row.update(action_flags)
    row["target_lactate"] = float(sample["target"]["value"])
    return row


def _validate_sample_contract(sample: dict[str, Any]) -> None:
    required_keys = ["target_time", "history", "target"]
    for key in required_keys:
        if key not in sample:
            raise ValueError(f"Missing required key: {key}")

    if not isinstance(sample["history"], list):
        raise ValueError("sample['history'] must be a list")

    target = sample["target"]
    if not isinstance(target, dict) or "value" not in target:
        raise ValueError("sample['target'] must be a dict with a 'value' field")

    for event in sample["history"]:
        if not isinstance(event, dict):
            raise ValueError("Every history item must be a dict")
        if "time" not in event:
            raise ValueError("Every history item must contain 'time'")
        if "labs" not in event:
            raise ValueError("Every history item must contain 'labs'")
        if "meds" not in event:
            raise ValueError("Every history item must contain 'meds'")


def _extract_lactate_history(
    history: list[dict[str, Any]],
) -> tuple[float | None, datetime | None, int]:
    last_lactate: float | None = None
    last_lactate_time: datetime | None = None
    num_lactate_history = 0

    for event in history:
        event_time = _parse_time(event["time"])
        for lab in event.get("labs", []):
            if not _is_lactate_lab(lab):
                continue
            value = lab.get("value")
            if value is None:
                continue
            last_lactate = float(value)
            last_lactate_time = event_time
            num_lactate_history += 1

    return last_lactate, last_lactate_time, num_lactate_history


def _extract_action_flags(
    history: list[dict[str, Any]],
    target_time: datetime,
    action_window_hours: float,
    action_names: list[str],
) -> dict[str, int]:
    window_start = target_time - timedelta(hours=action_window_hours)
    flags = {_action_column_name(name): 0 for name in action_names}

    for event in history:
        event_time = _parse_time(event["time"])
        if not (window_start <= event_time < target_time):
            continue

        med_names = [_normalize_text(name) for name in _extract_med_names(event)]
        for action_name in action_names:
            action_key = _normalize_text(action_name)
            if any(action_key in med_name for med_name in med_names):
                flags[_action_column_name(action_name)] = 1

    return flags


def _extract_med_names(event: dict[str, Any]) -> list[str]:
    med_names: list[str] = []
    for med in event.get("meds", []):
        if isinstance(med, str):
            med_names.append(med)
        elif isinstance(med, dict):
            for key in ("drug", "name", "med", "label"):
                value = med.get(key)
                if value:
                    med_names.append(str(value))
                    break
    return med_names


def _is_lactate_lab(lab: Any) -> bool:
    if not isinstance(lab, dict):
        return False

    itemid = str(lab.get("itemid", ""))
    name = _normalize_text(str(lab.get("name", "")))
    return itemid == LACTATE_ITEMID or name == "lactate"


def _action_column_name(action_name: str) -> str:
    safe_name = re.sub(r"[^A-Za-z0-9]+", "_", action_name).strip("_")
    return f"action_{safe_name}"


def _normalize_text(value: str) -> str:
    return value.strip().lower()


def _parse_time(value: str) -> datetime:
    return datetime.fromisoformat(value)
