#!/usr/bin/env python3
"""
Helper script to load configuration and output as shell environment variables.
シェルスクリプトから設定を読み込むためのヘルパースクリプト

Usage in bash:
  eval "$(python scripts/load_config.py)"
"""

import sys
import os

# Add src directory to Python path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from config import get_data_raw_dir, get_data_fig_dir, get_data_distance_dir


def main():
    """Output configuration as shell environment variables."""
    print(f'export DATA_RAW_DIR="{get_data_raw_dir()}"')
    print(f'export DATA_FIG_DIR="{get_data_fig_dir()}"')
    print(f'export DATA_DISTANCE_DIR="{get_data_distance_dir()}"')


if __name__ == '__main__':
    main()
