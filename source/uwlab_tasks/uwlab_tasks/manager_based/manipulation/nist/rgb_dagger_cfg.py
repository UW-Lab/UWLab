# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""RGB DAgger scenes for NIST rod, medium gear and M16 nut experts.

Each DAgger environment is its expert's PPO training environment plus the side and wrist cameras, at the full
gravity the experts finished their gravity curriculum at.
"""

from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from uwlab_tasks.manager_based.manipulation.rgb_dagger_env_cfg import (
    SIDE_CAMERA,
    RGBDAggerSceneCfg,
    TwoCameraRGBDAggerObservationsCfg,
    VisualDREventsCfg,
    appearance_event,
    dome_light_event,
    use_ovrtx,
)

from .gear_mesh_env_cfg import (
    GearMeshMediumEventsCfg,
    NISTGearMeshMediumRelOSCSim2RealEnvCfg,
    NISTGearMeshMediumSceneCfg,
)
from .nut_thread_env_cfg import (
    NISTNutThreadRelOSCSim2RealRealisticDREnvCfg,
    NISTNutThreadSceneCfg,
    NutThreadEventsRealisticDRCfg,
)
from .rel_osc_env_cfg import NISTRelOSCSim2RealRealisticDREnvCfg, Sim2RealEventsRealisticDRCfg
from .scene_cfg import NISTSim2RealSceneCfg


@configclass
class NISTRGBDAggerObservationsCfg(TwoCameraRGBDAggerObservationsCfg):
    """Keep the PPO teacher's rod/board point cloud and NIST pose targets."""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.pointcloud.scene_pc.params["rod_cfg"] = SceneEntityCfg("rod")
        self.pointcloud.scene_pc.params["board_cfg"] = SceneEntityCfg("nistboard")
        for name, target, root in (
            ("insertive_in_wrist", "rod", "robot"),
            ("receptive_in_wrist", "nistboard", "robot"),
            ("insertive_in_receptive", "rod", "nistboard"),
        ):
            term = getattr(self.aux_target, name)
            term.params["target_asset_cfg"] = SceneEntityCfg(target)
            term.params["root_asset_cfg"] = (
                SceneEntityCfg(root, body_names="wrist_3_link") if root == "robot" else SceneEntityCfg(root)
            )


@configclass
class NISTRGBDAggerSceneCfg(RGBDAggerSceneCfg):
    """Cameras and curtains for the NIST robot, whose root is yawed 180 deg about z.

    The side camera is mounted on the robot root, so its mount is yawed with it and sees the board from the same
    viewpoint.
    """

    side_camera = SIDE_CAMERA.replace(
        offset=SIDE_CAMERA.offset.replace(
            pos=(-0.8323904, -0.5877843, 0.2805111), rot=(-0.51336143, 0.22122445, 0.29008842, -0.77676798)
        )
    )


@configclass
class NISTRodRGBDAggerSceneCfg(NISTRGBDAggerSceneCfg, NISTSim2RealSceneCfg):
    pass


@configclass
class NISTGearRGBDAggerSceneCfg(NISTRGBDAggerSceneCfg, NISTGearMeshMediumSceneCfg):
    pass


@configclass
class NISTNutRGBDAggerSceneCfg(NISTRGBDAggerSceneCfg, NISTNutThreadSceneCfg):
    pass


@configclass
class NISTVisualDREventsCfg(VisualDREventsCfg):
    randomize_appearance = appearance_event("rod", "nistboard")
    randomize_dome_light = dome_light_event("/World/DomeLight")


@configclass
class NISTRodRGBDAggerEventsCfg(NISTVisualDREventsCfg, Sim2RealEventsRealisticDRCfg):
    pass


@configclass
class NISTGearRGBDAggerEventsCfg(NISTVisualDREventsCfg, GearMeshMediumEventsCfg):
    pass


@configclass
class NISTNutRGBDAggerEventsCfg(NISTVisualDREventsCfg, NutThreadEventsRealisticDRCfg):
    randomize_appearance = appearance_event("rod", "nistboard", "bolt")


def _configure_dagger(cfg) -> None:
    """Full gravity (the experts' final curriculum regime), OVRTX cameras and reset types sampled uniformly."""
    cfg.curriculum.gravity = None
    cfg.sim.gravity = (0.0, 0.0, -9.81)
    if getattr(cfg.events, "variable_gravity", None) is not None:
        cfg.events.variable_gravity.params["gravity_distribution_params"] = ((0.0, 0.0, -9.81), (0.0, 0.0, -9.81))
    use_ovrtx(cfg.scene.side_camera)
    use_ovrtx(cfg.scene.wrist_camera)
    cfg.events.reset_positioning.params["sgs"] = False


@configclass
class NISTRodRGBDAggerCfg(NISTRelOSCSim2RealRealisticDREnvCfg):
    scene: NISTRodRGBDAggerSceneCfg = NISTRodRGBDAggerSceneCfg(num_envs=128, env_spacing=2.0)
    observations: NISTRGBDAggerObservationsCfg = NISTRGBDAggerObservationsCfg()
    events: NISTRodRGBDAggerEventsCfg = NISTRodRGBDAggerEventsCfg()
    num_rerenders_on_reset: int = 1

    def __post_init__(self) -> None:
        super().__post_init__()
        _configure_dagger(self)


@configclass
class NISTGearRGBDAggerCfg(NISTGearMeshMediumRelOSCSim2RealEnvCfg):
    scene: NISTGearRGBDAggerSceneCfg = NISTGearRGBDAggerSceneCfg(num_envs=128, env_spacing=2.0)
    observations: NISTRGBDAggerObservationsCfg = NISTRGBDAggerObservationsCfg()
    events: NISTGearRGBDAggerEventsCfg = NISTGearRGBDAggerEventsCfg()
    num_rerenders_on_reset: int = 1

    def __post_init__(self) -> None:
        super().__post_init__()
        _configure_dagger(self)


@configclass
class NISTNutRGBDAggerCfg(NISTNutThreadRelOSCSim2RealRealisticDREnvCfg):
    scene: NISTNutRGBDAggerSceneCfg = NISTNutRGBDAggerSceneCfg(num_envs=128, env_spacing=2.0)
    observations: NISTRGBDAggerObservationsCfg = NISTRGBDAggerObservationsCfg()
    events: NISTNutRGBDAggerEventsCfg = NISTNutRGBDAggerEventsCfg()
    num_rerenders_on_reset: int = 1

    def __post_init__(self) -> None:
        super().__post_init__()  # keeps the nut recipe's bolt point-cloud slot
        _configure_dagger(self)
