# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# Copyright (c) 2024-2027, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""M16 nut threading on the NIST board."""

import math
import torch

import isaaclab.envs.mdp as base_mdp
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass

from . import factory_assets_cfg as assets
from . import mdp as v2_mdp
from .assembly_keypoints import (
    BOLT_M16,
    BOLT_M16_ON_NIST_BOARD,
    BOLT_M16_TIP,
    NIST_BOARD,
    NUT_M16,
    NUT_M16_GRASP_MIDDLE,
    Offset,
)
from .env_cfg import GRIPPER_GRASP_OFFSET, NIST_BOARD_SIM2REAL_RANGE, ROD_AIR_RANGE
from .factory_profiles import NUT_THREAD_M16_PROFILE
from .rel_osc_env_cfg import (
    NISTRelOSCSim2RealRealisticDREnvCfg,
    Sim2RealEventsRealisticDRCfg,
    TerminationsCfg,
    _reset_positioning_term,
)
from .scene_cfg import NISTSim2RealSceneCfg

# Hover above the bolt tip with randomized world yaw.
NUT_GRASPED_HOVER_RANGE = {
    "x": (-0.005, 0.005),
    "y": (-0.005, 0.005),
    "z": (0.0, 0.035),
    "roll": (0.0, 0.0),
    "pitch": (math.pi / 2 - 0.5, math.pi / 2 + 0.5),
    "yaw": (-math.pi, math.pi),
}

# Low enough that a dropped nut can't sink into the board between collision checks and get kicked sideways.
NUT_AIR_RANGE = {**ROD_AIR_RANGE, "z": (0.028, 0.08)}
NUT_GRASP_AIR_POSE_RANGE = {
    "x": (-0.005, 0.005),
    "y": (-0.005, 0.005),
    "z": (-0.015, 0.025),
    "roll": (-0.1, 0.1),
    "pitch": (math.pi / 2 - 0.5, math.pi / 2 + 0.5),
    "yaw": (math.pi - 2.09, math.pi + 2.09),
}
NUT_GRASP_ASSEMBLED_POSE_RANGE = {
    **NUT_GRASP_AIR_POSE_RANGE,
    "pitch": (math.pi / 2 - 1.0, math.pi / 2 + 1.0),
}

# Anchor grasps at the nut center and assembly at its bearing face.
_NUT_CHOOSER_KWARGS = dict(
    assembly_profile=NUT_THREAD_M16_PROFILE,
    held_symmetry_id="nist_nut",
    assembly_fraction_range=(0.0, 1.1),  # Allow 10% beyond the thread tip.
    held_grasp_anchor_offset=NUT_M16_GRASP_MIDDLE,
    held_align_offset=NUT_M16.assembled_offset,
    held_graspable_offset=NUT_M16.grasp_offset,
    hover_anchor_offset=BOLT_M16_TIP,
    gripper_grasp_offset=GRIPPER_GRASP_OFFSET,  # aligns the nut and bolt axes at the nominal hover pose
    rod_air_range=NUT_AIR_RANGE,
    grasp_air_pose_range=NUT_GRASP_AIR_POSE_RANGE,
    grasp_assembled_pose_range=NUT_GRASP_ASSEMBLED_POSE_RANGE,
    grasped_hover_pose_range=NUT_GRASPED_HOVER_RANGE,
    fixed_asset_cfg=SceneEntityCfg("bolt"),
)


@configclass
class NISTNutThreadSceneCfg(NISTSim2RealSceneCfg):
    """Sim2real scene retaining the NIST board and adding a separate nut/bolt pair."""

    # Replace the embedded convex bolt with the threaded SDF bolt.
    nistboard = assets.NISTBOARD_WITHOUT_M16_CFG
    rod = assets.NUT_M16_DYNAMIC_CFG
    bolt = assets.BOLT_M16_CFG


def _reset_board_and_bolt(
    env,
    env_ids: torch.Tensor,
    board_cfg: SceneEntityCfg,
    support_cfg: SceneEntityCfg,
    board_pose_range: dict[str, tuple[float, float]],
    board_bottom_offset: tuple[float, float, float],
    bolt_cfg: SceneEntityCfg,
    bolt_offset: Offset,
) -> None:
    """Reset the board, then rigidly place the bolt at its board-frame station."""
    if isinstance(env_ids, slice):
        env_ids = torch.arange(env.num_envs, device=env.device)[env_ids]
    v2_mdp.reset_object_pose_uniform(
        env,
        env_ids,
        asset_cfg=board_cfg,
        support_cfg=support_cfg,
        pose_range=board_pose_range,
        bottom_offset=board_bottom_offset,
    )
    board = env.scene[board_cfg.name]
    bolt = env.scene[bolt_cfg.name]
    bolt_pos, bolt_quat = bolt_offset.apply(board)
    bolt.write_root_pose_to_sim(torch.cat((bolt_pos[env_ids], bolt_quat[env_ids]), dim=-1), env_ids=env_ids)
    bolt.write_root_velocity_to_sim(torch.zeros((len(env_ids), 6), device=env.device), env_ids=env_ids)


@configclass
class NutThreadEventsRealisticDRCfg(Sim2RealEventsRealisticDRCfg):
    """Nut resets with the bolt positioned before reset-bank sampling."""

    reset_board = EventTerm(
        func=_reset_board_and_bolt,
        mode="reset",
        params={
            "board_cfg": SceneEntityCfg("nistboard"),
            "support_cfg": SceneEntityCfg("ur5_metal_support"),
            "board_pose_range": NIST_BOARD_SIM2REAL_RANGE,
            "board_bottom_offset": NIST_BOARD.bottom_offset.pos,
            "bolt_cfg": SceneEntityCfg("bolt"),
            "bolt_offset": BOLT_M16_ON_NIST_BOARD,
        },
    )

    reset_positioning = _reset_positioning_term(
        chooser_kwargs=_NUT_CHOOSER_KWARGS,
        fixed_asset_name="bolt",
        extra_obstacle_names=("nistboard",),
        reset_assets=("robot", "rod", "nistboard", "bolt"),
        readback_asset_pair=("rod", "bolt"),
        readback_min_separation=0.005,
    )

    # Oiled to dry plated steel threads.
    rand_material_rod = EventTerm(
        func=base_mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("rod"),
            "static_friction_range": (0.10, 0.40),
            "dynamic_friction_range": (0.10, 0.40),
            "restitution_range": (0.0, 0.3),
            "num_buckets": 256,
            "make_consistent": True,
        },
    )
    rand_material_bolt = EventTerm(
        func=v2_mdp.match_friction,
        mode="startup",
        params={"asset_cfg": SceneEntityCfg("bolt"), "source_cfg": SceneEntityCfg("rod")},
    )

    # Absolute mass avoids relying on instanceable USD mass overrides.
    rand_mass_rod = EventTerm(
        func=base_mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("rod"),
            "mass_distribution_params": (0.7 * 0.03, 1.3 * 0.03),
            "operation": "abs",
            "recompute_inertia": True,
        },
    )


@configclass
class NutThreadTerminationsCfg(TerminationsCfg):
    """Count the nut as tightened once it sits flat on the board, at any yaw."""

    # In-air nut resets sample negative board-frame x; widen the x bound so
    # accepted states start inside the termination bounds.
    rod_oob = DoneTerm(
        func=v2_mdp.rod_out_of_bound,
        params={"bounds": {"x": (-0.2, 1.0), "y": (-0.675, 0.675), "z": (-0.1, 1.0)}},
    )

    progress_context = DoneTerm(
        func=v2_mdp.progress_context,
        params={
            "orient_thresh": 0.025,
            "xy_thresh": 0.0025,
            "z_thresh": 0.0002,
            "z_min": -0.001,
            "held_geom": NUT_M16.replace(symmetry_id="nist_nut_any_yaw"),
            "fixed_geom": BOLT_M16,
            "fixed_key": "bolt",
        },
    )


@configclass
class NISTNutThreadRelOSCSim2RealRealisticDREnvCfg(NISTRelOSCSim2RealRealisticDREnvCfg):
    """M16 nut-threading task with symmetric point-cloud PPO."""

    scene: NISTNutThreadSceneCfg = NISTNutThreadSceneCfg(num_envs=128, env_spacing=2.0)
    events: NutThreadEventsRealisticDRCfg = NutThreadEventsRealisticDRCfg()
    terminations: NutThreadTerminationsCfg = NutThreadTerminationsCfg()

    def __post_init__(self) -> None:
        super().__post_init__()
        # Spend the fixed third point-cloud slot on the task-relevant bolt.
        self.observations.pointcloud.scene_pc.params["board_cfg"] = SceneEntityCfg("bolt")
