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
  --output-path reports/metrics/baseline_metrics.json
```

Config currently contains only training parameters:

```yaml
baseline_training:
  test_ratio: 0.2
  seed: 42
```

Pipeline layout:

- `scripts/`: CLI entrypoints
- `pipelines/`: ZenML pipeline definitions
- `steps/`: ZenML steps
- `configs/`: YAML/JSON configs
