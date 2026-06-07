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
        "threshold_metrics": _threshold_metrics(y_true, y_pred),
        "target_bin_metrics": _target_bin_metrics(y_true, y_pred),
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


def _threshold_metrics(y_true: list[float], y_pred: list[float]) -> dict[str, dict[str, Any]]:
    # Clinical cutoffs for elevated and severe lactate.
    return {
        "lactate_ge_2_0": _single_threshold_metrics(y_true, y_pred, threshold=2.0),
        "lactate_ge_4_0": _single_threshold_metrics(y_true, y_pred, threshold=4.0),
    }


def _single_threshold_metrics(
    y_true: list[float],
    y_pred: list[float],
    threshold: float,
) -> dict[str, float | int | None]:
    tp = fp = tn = fn = 0

    for true_value, pred_value in zip(y_true, y_pred, strict=True):
        true_positive = true_value >= threshold
        predicted_positive = pred_value >= threshold

        if true_positive and predicted_positive:
            tp += 1
        elif predicted_positive:
            fp += 1
        elif true_positive:
            fn += 1
        else:
            tn += 1

    precision = _safe_divide(tp, tp + fp)
    recall = _safe_divide(tp, tp + fn)
    return {
        "threshold": threshold,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": _f1(precision, recall),
        "false_negative_rate": _safe_divide(fn, tp + fn),
        "support_positive": tp + fn,
        "support_negative": tn + fp,
    }


def _target_bin_metrics(y_true: list[float], y_pred: list[float]) -> dict[str, dict[str, Any]]:
    # Group regression error by the true lactate severity band.
    bins = {
        "target_lt_2_0": [],
        "target_2_0_to_lt_4_0": [],
        "target_ge_4_0": [],
    }

    for true_value, pred_value in zip(y_true, y_pred, strict=True):
        error = pred_value - true_value
        if true_value < 2.0:
            bins["target_lt_2_0"].append(error)
        elif true_value < 4.0:
            bins["target_2_0_to_lt_4_0"].append(error)
        else:
            bins["target_ge_4_0"].append(error)

    return {name: _error_metrics(errors) for name, errors in bins.items()}


def _error_metrics(errors: list[float]) -> dict[str, float | int | None]:
    if not errors:
        return {"n": 0, "mae": None, "rmse": None, "mean_error": None}

    return {
        "n": len(errors),
        "mae": sum(abs(error) for error in errors) / len(errors),
        "rmse": (sum(error**2 for error in errors) / len(errors)) ** 0.5,
        "mean_error": sum(errors) / len(errors),
    }


def _safe_divide(numerator: float, denominator: float) -> float | None:
    if denominator == 0:
        return None
    return numerator / denominator


def _f1(precision: float | None, recall: float | None) -> float | None:
    if precision is None or recall is None or precision + recall == 0:
        return None
    return 2 * precision * recall / (precision + recall)
