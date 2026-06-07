from zenml import pipeline

from steps.build_lactate_feature_table import (
    build_lactate_feature_rows,
    load_lactate_samples,
    save_lactate_feature_table,
    summarize_lactate_feature_table,
)


@pipeline
def lactate_feature_table_pipeline(
    input_path: str,
    output_path: str,
    action_window_hours: float,
    action_names: list[str],
) -> None:
    samples = load_lactate_samples(input_path=input_path)
    feature_rows = build_lactate_feature_rows(
        samples=samples,
        action_window_hours=action_window_hours,
        action_names=action_names,
    )
    save_lactate_feature_table(feature_rows=feature_rows, output_path=output_path)
    summarize_lactate_feature_table(feature_rows=feature_rows, action_names=action_names)
