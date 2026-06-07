from zenml import pipeline

from steps.evaluate import evaluate_last_lactate_baseline, save_baseline_metrics
from steps.load_lactate_dataset import load_lactate_dataset
from steps.split_dataset import split_dataset_by_hadm_id
from steps.train_baseline import train_last_lactate_baseline


@pipeline
def baseline_training_pipeline(
    input_path: str,
    output_path: str,
    test_ratio: float,
    seed: int,
) -> None:
    rows = load_lactate_dataset(input_path=input_path)
    train_rows, test_rows = split_dataset_by_hadm_id(
        rows=rows,
        test_ratio=test_ratio,
        seed=seed,
    )
    fallback_mean = train_last_lactate_baseline(train_rows=train_rows)
    metrics = evaluate_last_lactate_baseline(
        train_rows=train_rows,
        test_rows=test_rows,
        fallback_mean=fallback_mean,
        input_path=input_path,
        test_ratio=test_ratio,
        seed=seed,
    )
    save_baseline_metrics(metrics=metrics, output_path=output_path)
