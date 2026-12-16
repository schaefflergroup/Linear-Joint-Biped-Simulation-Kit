# SPDX-License-Identifier: BSD-3-Clause
"""Project-owned asset paths; does not change Isaac Lab's global asset root."""

import os
from pathlib import Path

ROBOT_ASSET_DIR = os.environ.get(
    "PARALLEL_TRANSMISSION_ROBOT_ASSET_DIR", str(Path(__file__).resolve().parent / "robots")
)
"""Robot asset directory containing ``Schaeffler/``; override before importing robot configs."""
