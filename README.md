# World Model Medical

Minimal EHR world model reproduction using MIMIC-IV demo and ZenML.

## Baseline training

The baseline predicts the next lactate value with:

- the last lactate value from patient history when available
- the training target mean as fallback

Run from the project root:

```bash
python -m scripts.run_training_baseline \
  --config configs/baseline_training.yaml \
  --input-path physionet.org/files/mimic-iv-demo/2.2/derived/lactate_next_observation_v2_all_admissions.jsonl \
  --output-path reports/metrics/baseline_metrics.json \
  --test-ratio 0.2
```

Config currently contains the random seed:

```yaml
baseline_training:
  seed: 42
```

## Lactate feature table

Build a CSV table with last-Lactate features and medication/action flags:

```bash
python -m scripts.run_build_lactate_feature_table \
  --config configs/build_lactate_feature_table.yaml \
  --input-path physionet.org/files/mimic-iv-demo/2.2/derived/lactate_next_observation_v2_all_admissions.jsonl \
  --output-path reports/features/lactate_feature_table.csv
```

Feature table config contains the action lookback window and action names:

```yaml
lactate_feature_table:
  action_window_hours: 6.0
  action_names:
    - Tricor
    - Insulin
    - Lactated Ringers
    - Propofol
```

Pipeline layout:

- `scripts/`: CLI entrypoints
- `pipelines/`: ZenML pipeline definitions
- `steps/`: ZenML steps
- `configs/`: YAML/JSON configs
