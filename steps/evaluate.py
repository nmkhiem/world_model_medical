import json
from pathlib import Path
from typing import Any

from zenml import step
from zenml.logger import get_logger

logger = get_logger(__name__)


@step
def evaluate_last_lactate_baseline(
    train_rows: list[dict[str, Any]],
    test_rows: list[dict[str, Any]],
    fallback_mean: float,
    input_path: str,
    test_ratio: float,
    seed: int,
) -> dict[str, Any]:
    if not test_rows:
        raise ValueError("Cannot evaluate baseline with an empty test set.")

    y_true = []
    y_pred = []
    used_last_lactate = 0
    used_fallback = 0

    # Prediction rule: last historical lactate, or train mean if absent.
    for row in test_rows:
        true_value = _target_value(row)
        pred_value = _last_lactate_from_history(row)
        if pred_value is None:
            pred_value = fallback_mean
            used_fallback += 1
        else:
            used_last_lactate += 1

        y_true.append(true_value)
        y_pred.append(pred_value)

    metrics = {
        "task": "predict_next_lactate",
        "baseline": "last_lactate_with_train_mean_fallback",
        "input_path": input_path,
        "n_rows": len(train_rows) + len(test_rows),
        "n_train": len(train_rows),
        "n_test": len(test_rows),
        "n_train_hadm": len({row["hadm_id"] for row in train_rows}),
        "n_test_hadm": len({row["hadm_id"] for row in test_rows}),
        "test_ratio": test_ratio,
        "seed": seed,
        "train_target_mean": fallback_mean,
        "mae": _mae(y_true, y_pred),
        "rmse": _rmse(y_true, y_pred),
        "used_last_lactate": used_last_lactate,
        "used_fallback": used_fallback,
        "last_lactate_coverage": used_last_lactate / len(test_rows),
    }

    logger.info("MAE: %.4f", metrics["mae"])
    logger.info("RMSE: %.4f", metrics["rmse"])
    logger.info("Used last Lactate: %s", used_last_lactate)
    logger.info("Used fallback: %s", used_fallback)
    return metrics


@step
def save_baseline_metrics(metrics: dict[str, Any], output_path: str) -> str:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    # Save a plain JSON report alongside ZenML artifacts for quick inspection.
    path.write_text(json.dumps(metrics, indent=2))

    logger.info("Saved baseline metrics to %s", path)
    return str(path)


def _target_value(row: dict[str, Any]) -> float:
    return float(row["target"]["value"])


def _last_lactate_from_history(row: dict[str, Any]) -> float | None:
    last_value = None

    # MIMIC lactate can be identified by label or itemid 50813.
    for event in row.get("history", []):
        for lab in event.get("labs", []):
            is_lactate = lab.get("name") == "Lactate" or str(lab.get("itemid")) == "50813"
            if is_lactate and lab.get("value") is not None:
                last_value = float(lab["value"])

    return last_value


def _mae(y_true: list[float], y_pred: list[float]) -> float:
    return sum(abs(a - b) for a, b in zip(y_true, y_pred, strict=True)) / len(y_true)


def _rmse(y_true: list[float], y_pred: list[float]) -> float:
    return (sum((a - b) ** 2 for a, b in zip(y_true, y_pred, strict=True)) / len(y_true)) ** 0.5
