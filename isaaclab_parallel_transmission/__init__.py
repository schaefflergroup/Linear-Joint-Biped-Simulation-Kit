# SPDX-License-Identifier: BSD-3-Clause
"""Standalone parallel-transmission integration.

Import ``isaaclab_parallel_transmission.tasks`` after starting Isaac Sim to register
environments. Importing this root does not start Kit or load robots, tasks, or UI.
"""

from pathlib import Path

EXTENSION_ROOT = Path(__file__).resolve().parent.parent
__version__ = "0.1.0"
ISAACLAB_BASE_COMMIT = "4df6560e187f2cc66685b41b21b259f4485d0c22"
