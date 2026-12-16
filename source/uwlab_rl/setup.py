# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Installation script for the 'uwlab_rl' python package."""

import itertools
import os
import toml

from setuptools import setup

# Obtain the extension data from the extension.toml file
EXTENSION_PATH = os.path.dirname(os.path.realpath(__file__))
# Read the extension.toml file
EXTENSION_TOML_DATA = toml.load(os.path.join(EXTENSION_PATH, "config", "extension.toml"))

# Minimum dependencies required prior to installation
INSTALL_REQUIRES = [
    # generic
    # rsl_rl's WandbSummaryWriter still passes ``wandb.Settings(start_method="thread")``;
    # wandb removed that field and its Settings model rejects unknown fields, so newer
    # releases fail at the first log call. 0.19.x is the last series that accepts it.
    "wandb>=0.19.6,<0.20",
]

PYTORCH_INDEX_URL = ["https://download.pytorch.org/whl/cu118"]

# UW Lab's RSL-RL fork: distributed training, observation clipping and logger fixes.
RSL_RL_COMMIT = "3a5d31346547884e3bf574120a6e53374ea50957"
EXTRAS_REQUIRE = {
    "rsl-rl": [os.environ.get("UWLAB_RSL_RL_SPEC") or f"rsl-rl-lib @ git+https://github.com/UW-Lab/rsl_rl.git@{RSL_RL_COMMIT}"],
}

# Cumulation of all extra-requires
EXTRAS_REQUIRE["all"] = list(itertools.chain.from_iterable(EXTRAS_REQUIRE.values()))
# Remove duplicates in the all list to avoid double installations
EXTRAS_REQUIRE["all"] = list(set(EXTRAS_REQUIRE["all"]))

# Installation operation
setup(
    name="uwlab_rl",
    author="UW Lab Project Developers",
    maintainer="UW Lab Project Developers",
    url=EXTENSION_TOML_DATA["package"]["repository"],
    version=EXTENSION_TOML_DATA["package"]["version"],
    description=EXTENSION_TOML_DATA["package"]["description"],
    keywords=EXTENSION_TOML_DATA["package"]["keywords"],
    license="BSD-3-Clause",
    include_package_data=True,
    python_requires=">=3.12,<3.13",
    install_requires=INSTALL_REQUIRES,
    dependency_links=PYTORCH_INDEX_URL,
    extras_require=EXTRAS_REQUIRE,
    packages=["uwlab_rl"],
    classifiers=[
        "Natural Language :: English",
        "Programming Language :: Python :: 3.12",
        "Isaac Sim :: 6.2.0",
    ],
    zip_safe=False,
)
