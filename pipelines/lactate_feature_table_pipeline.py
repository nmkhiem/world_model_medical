from zenml import pipeline

from steps.build_lactate_feature_table import (
    build_action_feature_rows,
    build_base_feature_rows,
    build_lactate_history_feature_rows,
    extract_lactate_lab_events,
    extract_medication_events,
    load_lactate_samples,
    merge_lactate_feature_rows,
    normalize_action_names,
    save_lactate_feature_table,
    summarize_lactate_feature_table,
    validate_lactate_samples,
)


@pipeline
def lactate_feature_table_pipeline(
    input_path: str,
    output_path: str,
    action_window_hours: float,
    action_names: list[str],
) -> None:
    samples = load_lactate_samples(input_path=input_path)
    validated_samples = validate_lactate_samples(samples=samples)
    action_specs = normalize_action_names(action_names=action_names)
    base_rows = build_base_feature_rows(samples=validated_samples)
    lactate_events = extract_lactate_lab_events(samples=validated_samples)
    lactate_rows = build_lactate_history_feature_rows(
        samples=validated_samples,
        sample_lactate_events=lactate_events,
    )
    medication_events = extract_medication_events(samples=validated_samples)
    action_rows = build_action_feature_rows(
        samples=validated_samples,
        sample_medication_events=medication_events,
        action_window_hours=action_window_hours,
        action_specs=action_specs,
    )
    feature_rows = merge_lactate_feature_rows(
        base_rows=base_rows,
        lactate_rows=lactate_rows,
        action_rows=action_rows,
    )
    save_lactate_feature_table(feature_rows=feature_rows, output_path=output_path)
    summarize_lactate_feature_table(feature_rows=feature_rows, action_specs=action_specs)
