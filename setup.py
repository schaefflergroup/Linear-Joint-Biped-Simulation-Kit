# SPDX-License-Identifier: BSD-3-Clause
"""Install the standalone parallel-transmission extension into an Isaac Lab environment."""

from setuptools import find_packages, setup

setup(
    name="isaaclab_parallel_transmission",
    version="0.1.0",
    description="Parallel-transmission actuators, robots, tasks, and AMP integration for Isaac Lab",
    license="BSD-3-Clause AND CC-BY-NC-ND-4.0",
    packages=find_packages(include=["isaaclab_parallel_transmission", "isaaclab_parallel_transmission.*"]),
    include_package_data=True,
    python_requires=">=3.10",
    install_requires=["isaaclab", "isaaclab_assets", "isaaclab_tasks"],
    extras_require={"rl": ["isaaclab_rl", "rsl-rl-lib==5.0.1"], "test": ["pytest"]},
    zip_safe=False,
)
