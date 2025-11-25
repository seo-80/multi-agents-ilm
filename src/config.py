"""
Configuration loader for the simulation project.
このモジュールはconfig.yamlから設定を読み込みます。
"""

import os
import yaml
from pathlib import Path


def get_project_root():
    """Get the project root directory."""
    # このファイルのディレクトリから親ディレクトリに移動
    return Path(__file__).parent.parent


def load_config():
    """Load configuration from config.yaml."""
    config_path = get_project_root() / "config.yaml"

    if not config_path.exists():
        raise FileNotFoundError(
            f"Configuration file not found: {config_path}\n"
            "Please create config.yaml in the project root directory."
        )

    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)

    return config


def get_paths():
    """Get directory paths from configuration."""
    config = load_config()
    return config.get('paths', {})


def get_data_raw_dir():
    """Get the raw data directory path."""
    return get_paths().get('data_raw', 'data/naive_simulation/raw')


def get_data_fig_dir():
    """Get the figure output directory path."""
    return get_paths().get('data_fig', 'data/naive_simulation/fig')


def get_data_distance_dir():
    """Get the distance data directory path."""
    return get_paths().get('data_distance', 'data/naive_simulation/distance')
