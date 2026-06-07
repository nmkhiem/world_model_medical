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
    samples: list[dict[str, Any]] = []

    # Input is JSONL: one Lactate prediction sample per non-empty line.
    with path.open() as f:
        for line_number, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                samples.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at line {line_number}: {path}") from exc

    if not samples:
        raise ValueError(f"No rows loaded from {path}")

    logger.info("Loaded %s Lactate samples from %s", len(samples), path)
    return samples


@step
def validate_lactate_samples(samples: list[dict[str, Any]]) -> list[dict[str, Any]]:
    for sample in samples:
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

    logger.info("Validated %s Lactate samples", len(samples))
    return samples


@step
def normalize_action_names(action_names: list[str]) -> list[dict[str, str]]:
    action_specs = []
    for action_name in action_names:
        safe_name = re.sub(r"[^A-Za-z0-9]+", "_", action_name).strip("_")
        action_specs.append(
            {
                "name": action_name,
                "key": action_name.strip().lower(),
                "column": f"action_{safe_name}",
            }
        )

    logger.info("Normalized %s action names", len(action_specs))
    return action_specs


@step
def build_base_feature_rows(samples: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = [
        {
            "subject_id": sample.get("subject_id"),
            "hadm_id": sample.get("hadm_id"),
            "target_time": sample["target_time"],
            "target_lactate": float(sample["target"]["value"]),
        }
        for sample in samples
    ]

    logger.info("Built %s base feature rows", len(rows))
    return rows


@step
def extract_lactate_lab_events(samples: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    sample_lactate_events = []

    for sample in samples:
        lactate_events = []
        for event in sample["history"]:
            for lab in event.get("labs", []):
                if not isinstance(lab, dict):
                    continue

                itemid = str(lab.get("itemid", ""))
                lab_name = str(lab.get("name", "")).strip().lower()
                if itemid != LACTATE_ITEMID and lab_name != "lactate":
                    continue

                value = lab.get("value")
                if value is not None:
                    lactate_events.append({"time": event["time"], "value": float(value)})

        sample_lactate_events.append(lactate_events)

    logger.info("Extracted Lactate lab events for %s samples", len(sample_lactate_events))
    return sample_lactate_events


@step
def build_lactate_history_feature_rows(
    samples: list[dict[str, Any]],
    sample_lactate_events: list[list[dict[str, Any]]],
) -> list[dict[str, Any]]:
    rows = []

    for sample, lactate_events in zip(samples, sample_lactate_events, strict=True):
        target_time = datetime.fromisoformat(sample["target_time"])
        last_event = lactate_events[-1] if lactate_events else None

        if last_event is None:
            last_lactate = None
            time_since_last_lactate_hours = None
        else:
            last_lactate = last_event["value"]
            last_lactate_time = datetime.fromisoformat(last_event["time"])
            time_since_last_lactate_hours = (
                target_time - last_lactate_time
            ).total_seconds() / 3600

        rows.append(
            {
                "last_lactate": last_lactate,
                "time_since_last_lactate_hours": time_since_last_lactate_hours,
                "num_lactate_history": len(lactate_events),
            }
        )

    logger.info("Built %s Lactate history feature rows", len(rows))
    return rows


@step
def extract_medication_events(samples: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    sample_medication_events = []

    for sample in samples:
        medication_events = []
        for event in sample["history"]:
            med_names = []
            for med in event.get("meds", []):
                if isinstance(med, str):
                    med_names.append(med.strip().lower())
                elif isinstance(med, dict):
                    for key in ("drug", "name", "med", "label"):
                        value = med.get(key)
                        if value:
                            med_names.append(str(value).strip().lower())
                            break

            medication_events.append({"time": event["time"], "med_names": med_names})

        sample_medication_events.append(medication_events)

    logger.info("Extracted medication events for %s samples", len(sample_medication_events))
    return sample_medication_events


@step
def build_action_feature_rows(
    samples: list[dict[str, Any]],
    sample_medication_events: list[list[dict[str, Any]]],
    action_window_hours: float,
    action_specs: list[dict[str, str]],
) -> list[dict[str, int]]:
    rows = []

    for sample, medication_events in zip(samples, sample_medication_events, strict=True):
        target_time = datetime.fromisoformat(sample["target_time"])
        window_start = target_time - timedelta(hours=action_window_hours)
        flags = {action_spec["column"]: 0 for action_spec in action_specs}

        for event in medication_events:
            event_time = datetime.fromisoformat(event["time"])
            if not (window_start <= event_time < target_time):
                continue

            for action_spec in action_specs:
                if any(action_spec["key"] in med_name for med_name in event["med_names"]):
                    flags[action_spec["column"]] = 1

        rows.append(flags)

    logger.info("Built %s action feature rows", len(rows))
    return rows


@step
def merge_lactate_feature_rows(
    base_rows: list[dict[str, Any]],
    lactate_rows: list[dict[str, Any]],
    action_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    if len(base_rows) != len(lactate_rows) or len(base_rows) != len(action_rows):
        raise ValueError("Base, Lactate, and action rows must have the same length.")

    feature_rows = []
    for base_row, lactate_row, action_row in zip(
        base_rows,
        lactate_rows,
        action_rows,
        strict=True,
    ):
        row = dict(base_row)
        row.update(lactate_row)
        row.update(action_row)
        feature_rows.append(row)

    logger.info("Merged %s Lactate feature rows", len(feature_rows))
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
    action_specs: list[dict[str, str]],
) -> dict[str, Any]:
    action_columns = [action_spec["column"] for action_spec in action_specs]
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
