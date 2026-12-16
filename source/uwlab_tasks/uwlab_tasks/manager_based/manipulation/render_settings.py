# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Isaac RTX render settings shared by the manipulation task configs."""

from __future__ import annotations

from typing import TYPE_CHECKING

from isaaclab.managers import EventTermCfg
from isaaclab.sensors import CameraCfg
from isaaclab_isaacsim.renderers import IsaacRtxRendererCfg, IsaacRtxRendererGlobalSettingsCfg

if TYPE_CHECKING:
    import torch

    from isaaclab.envs import ManagerBasedEnv, ManagerBasedEnvCfg


def apply_isaac_rtx_settings(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | None,
    settings: IsaacRtxRendererGlobalSettingsCfg,
):
    """Apply process-global RTX settings during environment startup."""
    if settings.antialiasing_mode is not None:
        import isaaclab.sim as sim_utils

        sim_utils.enable_extension("omni.replicator.core")
    from isaaclab_isaacsim.renderers.isaac_rtx_renderer_utils import apply_isaac_rtx_global_settings  # needs Kit

    apply_isaac_rtx_global_settings(settings)


def configure_isaac_rtx(env_cfg: ManagerBasedEnvCfg, **settings: bool | str):
    """Add the task's Isaac RTX settings: a startup event and the renderer of every camera."""
    global_settings = IsaacRtxRendererGlobalSettingsCfg(**settings)
    env_cfg.events.render_settings = EventTermCfg(
        func=apply_isaac_rtx_settings, mode="startup", params={"settings": global_settings}
    )
    for sensor_cfg in vars(env_cfg.scene).values():
        if isinstance(sensor_cfg, CameraCfg):
            sensor_cfg.renderer_cfg = IsaacRtxRendererCfg(
                enable_scene_partitioning=False, global_settings=global_settings.copy()
            )
