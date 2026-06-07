import json
from pathlib import Path
from typing import Any

import click
import yaml
from zenml.logger import get_logger

from pipelines.baseline_pipeline import baseline_training_pipeline

logger = get_logger(__name__)


def _read_config_file(config_path: Path) -> dict[str, Any]:
    with config_path.open() as f:
        if config_path.suffix.lower() == ".json":
            data = json.load(f)
        else:
            data = yaml.safe_load(f)

    if not isinstance(data, dict):
        raise click.ClickException("Config file must contain a mapping/object.")

    return data


def load_config(config_path: Path) -> int:
    raw_config = _read_config_file(config_path)
    config_data = raw_config.get("baseline_training", raw_config)
    if not isinstance(config_data, dict):
        raise click.ClickException("baseline_training config must contain a mapping/object.")

    required_keys = {"seed"}
    missing_keys = sorted(required_keys - set(config_data))
    if missing_keys:
        raise click.ClickException(f"Missing required config keys: {', '.join(missing_keys)}")

    return int(config_data["seed"])


@click.command()
@click.option(
    "--config",
    "config_path",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    required=True,
    help="Path to a YAML or JSON baseline training config file.",
)
@click.option(
    "--input-path",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    required=True,
    help="Path to the input JSONL file.",
)
@click.option(
    "--output-path",
    type=click.Path(dir_okay=False, path_type=Path),
    required=True,
    help="Path to the output metrics JSON file.",
)
@click.option(
    "--test-ratio",
    type=float,
    required=True,
    help="Ratio of admissions to use as the test set.",
)
def main(config_path: Path, input_path: Path, output_path: Path, test_ratio: float) -> None:
    if not 0 < test_ratio < 1:
        raise click.ClickException("test_ratio must be greater than 0 and less than 1.")

    seed = load_config(config_path.resolve())
    logger.info("Loaded baseline training config from %s", config_path)
    logger.info("Input path: %s", input_path)
    logger.info("Output path: %s", output_path)
    logger.info("Test ratio: %s", test_ratio)

    baseline_training_pipeline(
        input_path=str(input_path),
        output_path=str(output_path),
        test_ratio=test_ratio,
        seed=seed,
    )


if __name__ == "__main__":
    main()
