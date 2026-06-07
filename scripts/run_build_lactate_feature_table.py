import json
from pathlib import Path
from typing import Any

import click
import yaml
from zenml.logger import get_logger

from pipelines.lactate_feature_table_pipeline import lactate_feature_table_pipeline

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


def load_config(config_path: Path) -> tuple[float, list[str]]:
    raw_config = _read_config_file(config_path)
    config = raw_config.get("lactate_feature_table", raw_config)
    if not isinstance(config, dict):
        raise click.ClickException("lactate_feature_table config must contain a mapping/object.")

    required_keys = {"action_window_hours", "action_names"}
    missing_keys = sorted(required_keys - set(config))
    if missing_keys:
        raise click.ClickException(f"Missing required config keys: {', '.join(missing_keys)}")

    action_window_hours = float(config["action_window_hours"])
    action_names_config = config["action_names"]
    if not isinstance(action_names_config, list):
        raise click.ClickException("action_names must be a list.")

    action_names = [str(name) for name in action_names_config]
    if action_window_hours <= 0:
        raise click.ClickException("action_window_hours must be greater than 0.")
    if not action_names:
        raise click.ClickException("action_names must contain at least one action.")

    return action_window_hours, action_names


@click.command()
@click.option(
    "--config",
    "config_path",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    required=True,
    help="Path to a YAML or JSON feature table config file.",
)
@click.option(
    "--input-path",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    required=True,
    help="Path to lactate_next_observation JSONL.",
)
@click.option(
    "--output-path",
    type=click.Path(dir_okay=False, path_type=Path),
    required=True,
    help="Path to output CSV feature table.",
)
def main(config_path: Path, input_path: Path, output_path: Path) -> None:
    action_window_hours, action_names = load_config(config_path.resolve())
    logger.info("Loaded Lactate feature table config from %s", config_path)
    logger.info("Input path: %s", input_path)
    logger.info("Output path: %s", output_path)
    logger.info("Action window hours: %s", action_window_hours)
    logger.info("Action names: %s", action_names)

    lactate_feature_table_pipeline(
        input_path=str(input_path),
        output_path=str(output_path),
        action_window_hours=action_window_hours,
        action_names=action_names,
    )


if __name__ == "__main__":
    main()
