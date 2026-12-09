# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""RGB DAgger environment for OmniReset UR7e assembly tasks.

The default scene is peg. Other tasks can select their training scene and
teacher checkpoint without changing the camera or observation contract.
"""

from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from uwlab_tasks.manager_based.manipulation.rgb_dagger_env_cfg import (
    RGBDAggerSceneCfg,
    TwoCameraRGBDAggerObservationsCfg,
    VisualDREventsCfg,
    appearance_event,
    dome_light_event,
    use_ovrtx,
)

from .rl_state_cfg import (
    AssemblyTrainEventsCfg,
    AssemblyTrainSceneCfg,
    DrawerTrainSceneCfg,
    LegTrainSceneCfg,
    Ur7eRobotiq2f85RelCartesianOSCTrainCfg,
)


@configclass
class OmniResetRGBDAggerSceneCfg(RGBDAggerSceneCfg, AssemblyTrainSceneCfg):
    """Training scene with the calibrated UR7e side and wrist cameras."""


@configclass
class OmniResetRGBDAggerEventsCfg(VisualDREventsCfg, AssemblyTrainEventsCfg):
    """Training events plus visual domain randomization."""

    randomize_appearance = appearance_event("insertive_object", "receptive_object")
    randomize_dome_light = dome_light_event("/World/skyLight")


@configclass
class OmniResetRGBDAggerCfg(Ur7eRobotiq2f85RelCartesianOSCTrainCfg):
    """Point-cloud teacher and RGB student on training Newton physics."""

    scene: OmniResetRGBDAggerSceneCfg = OmniResetRGBDAggerSceneCfg(num_envs=240, env_spacing=1.5)
    observations: TwoCameraRGBDAggerObservationsCfg = TwoCameraRGBDAggerObservationsCfg()
    events: OmniResetRGBDAggerEventsCfg = OmniResetRGBDAggerEventsCfg()
    num_rerenders_on_reset: int = 1

    def __post_init__(self) -> None:
        super().__post_init__()
        # the training configuration puts every camera on the Kit renderer
        use_ovrtx(self.scene.side_camera)
        use_ovrtx(self.scene.wrist_camera)


@configclass
class OmniResetPegRGBDAggerCfg(OmniResetRGBDAggerCfg):
    """Peg: the pose targets use the peg's canonical symmetric pose, which the image cannot disambiguate."""

    def __post_init__(self) -> None:
        super().__post_init__()
        for term in (
            self.observations.aux_target.insertive_in_wrist,
            self.observations.aux_target.insertive_in_receptive,
        ):
            term.params["symmetry_reference_cfg"] = SceneEntityCfg("receptive_object")


@configclass
class OmniResetLegRGBDAggerSceneCfg(RGBDAggerSceneCfg, LegTrainSceneCfg):
    pass


@configclass
class OmniResetLegRGBDAggerCfg(OmniResetRGBDAggerCfg):
    scene: OmniResetLegRGBDAggerSceneCfg = OmniResetLegRGBDAggerSceneCfg(num_envs=240, env_spacing=1.5)


@configclass
class OmniResetDrawerRGBDAggerSceneCfg(RGBDAggerSceneCfg, DrawerTrainSceneCfg):
    pass


@configclass
class OmniResetDrawerRGBDAggerCfg(OmniResetRGBDAggerCfg):
    scene: OmniResetDrawerRGBDAggerSceneCfg = OmniResetDrawerRGBDAggerSceneCfg(num_envs=240, env_spacing=1.5)
