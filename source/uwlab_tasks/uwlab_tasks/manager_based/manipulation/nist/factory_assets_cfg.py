# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""NIST assets in the robot-base frame."""

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
from isaaclab_newton.sim.schemas import NewtonCollisionCfg, NewtonSDFCollisionCfg

from uwlab_assets import UWLAB_SGS_ASSETS_DIR
from uwlab_assets.robots.ur7e import UR7E_ROBOTIQ_2F85_CFG

from .newton_assets import NISTUsdFileCfg, spawn_nist_usd

NISTBOARD_USD = f"{UWLAB_SGS_ASSETS_DIR}/Props/NIST/Taskboard/nistboard_rod.usd"
ROD_16MM_USD = f"{UWLAB_SGS_ASSETS_DIR}/Props/NIST/round_peg_16mm.usd"
CONNECTOR_BNC_PLUG_USD = f"{UWLAB_SGS_ASSETS_DIR}/Props/NIST/bnc_plug.usd"
GEAR_MEDIUM_USD = f"{UWLAB_SGS_ASSETS_DIR}/Props/NIST/gear_medium.usd"

NISTBOARD_TASK_SUITE_USD = f"{UWLAB_SGS_ASSETS_DIR}/Props/NIST/Taskboard/nistboard_bnc.usd"
RECTANGULAR_PEG_16MM_USD = f"{UWLAB_SGS_ASSETS_DIR}/Props/NIST/rectangular_peg_16mm.usd"
CONNECTOR_WATERPROOF_PLUG_USD = f"{UWLAB_SGS_ASSETS_DIR}/Props/NIST/waterproof_plug.usd"

BOLT_M16_USD = f"{UWLAB_SGS_ASSETS_DIR}/Props/NIST/bolt_m16.usd"
NUT_M16_USD = f"{UWLAB_SGS_ASSETS_DIR}/Props/NIST/nut_m16.usd"


GROUND_CFG = AssetBaseCfg(
    prim_path="/World/ground",
    spawn=sim_utils.GroundPlaneCfg(),
    init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, -0.868)),
)

DOMELIGHT_CFG = AssetBaseCfg(
    prim_path="/World/DomeLight",
    spawn=sim_utils.DomeLightCfg(color=(0.75, 0.75, 0.75), intensity=1500.0),
)


UR7E_OSC_ROBOT_CFG = UR7E_ROBOTIQ_2F85_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
UR7E_OSC_ROBOT_CFG.actuators["arm"].stiffness = 0.0
UR7E_OSC_ROBOT_CFG.actuators["arm"].damping = 0.0


UR7E_METAL_SUPPORT_CFG = RigidObjectCfg(
    prim_path="{ENV_REGEX_NS}/UR5MetalSupport",
    spawn=NISTUsdFileCfg(
        usd_path=f"{UWLAB_SGS_ASSETS_DIR}/Props/Mounts/UWPatVention2/Ur5MetalSupport/ur5plate.usd",
        rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(kinematic_enabled=True),
    ),
    init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, -0.013), rot=(0.0, 0.0, 0.0, 1.0)),
)

TABLE_CFG = RigidObjectCfg(
    prim_path="{ENV_REGEX_NS}/Table",
    spawn=NISTUsdFileCfg(
        usd_path=f"{UWLAB_SGS_ASSETS_DIR}/Props/Mounts/UWPatVention/pat_vention.usd",
        rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(kinematic_enabled=True),
    ),
    init_state=RigidObjectCfg.InitialStateCfg(pos=(0.4, 0.0, -0.881), rot=(0.0, 0.0, -0.70711, 0.70711)),
)

NISTBOARD_CFG = RigidObjectCfg(
    prim_path="{ENV_REGEX_NS}/NistBoard",
    spawn=NISTUsdFileCfg(
        usd_path=NISTBOARD_USD,
        mesh_collision_props=[
            sim_utils.UsdPhysicsMeshCollisionCfg(mesh_approximation_name="none"),
            NewtonSDFCollisionCfg(sdf_max_resolution=256),
        ],
        rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(kinematic_enabled=True),
    ),
    init_state=RigidObjectCfg.InitialStateCfg(pos=(0.4, 0.0, -0.013), rot=(0.0, 0.0, 0.0, 1.0)),
)

NISTBOARD_TASK_SUITE_CFG = RigidObjectCfg(
    prim_path="{ENV_REGEX_NS}/NistBoard",
    spawn=NISTUsdFileCfg(
        usd_path=NISTBOARD_TASK_SUITE_USD,
        mesh_collision_props=[
            sim_utils.UsdPhysicsMeshCollisionCfg(mesh_approximation_name="none"),
            NewtonSDFCollisionCfg(sdf_max_resolution=256),
        ],
        rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(kinematic_enabled=True),
    ),
    init_state=RigidObjectCfg.InitialStateCfg(pos=(0.4, 0.0, -0.013), rot=(0.0, 0.0, 0.0, 1.0)),
)

NISTBOARD_TASK_CFGS = {
    task: NISTBOARD_TASK_SUITE_CFG.replace(
        spawn=NISTBOARD_TASK_SUITE_CFG.spawn.replace(
            usd_path=f"{UWLAB_SGS_ASSETS_DIR}/Props/NIST/Taskboard/nistboard_{task}.usd"
        )
    )
    for task in ("waterproof", "bnc", "gear_medium", "rectangular_peg")
}


def _spawn_nistboard_without_embedded_m16(
    prim_path: str,
    cfg: sim_utils.UsdFileCfg,
    translation: tuple[float, float, float] | None = None,
    orientation: tuple[float, float, float, float] | None = None,
    **kwargs,
):
    """Replace the board's convex M16 bolt with a separate threaded SDF asset.

    Deactivate both embedded visual and collision prims before physics starts.
    Import USD spawners lazily to avoid loading pxr before SimulationApp.
    """
    prim = spawn_nist_usd(prim_path, cfg, translation, orientation, **kwargs)
    from isaaclab.sim.utils import find_matching_prim_paths, get_current_stage

    stage = get_current_stage()
    board_paths = find_matching_prim_paths(prim_path) or [str(prim.GetPath())]
    for concrete_path in board_paths:
        for suffix in ("visuals/bolt_m16", "collisions/bolt_m16"):
            embedded_bolt = stage.GetPrimAtPath(f"{concrete_path}/{suffix}")
            if not embedded_bolt.IsValid():
                raise RuntimeError(f"Expected embedded M16 prim is missing: {embedded_bolt.GetPath()}")
            if not embedded_bolt.SetActive(False):
                raise RuntimeError(f"Failed to deactivate embedded M16 prim: {embedded_bolt.GetPath()}")
    return prim


NISTBOARD_WITHOUT_M16_CFG = RigidObjectCfg(
    prim_path="{ENV_REGEX_NS}/NistBoard",
    spawn=NISTUsdFileCfg(
        func=_spawn_nistboard_without_embedded_m16,
        usd_path=NISTBOARD_USD,
        mesh_collision_props=[
            sim_utils.UsdPhysicsMeshCollisionCfg(mesh_approximation_name="none"),
            NewtonSDFCollisionCfg(sdf_max_resolution=256),
        ],
        rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(kinematic_enabled=True),
    ),
    init_state=RigidObjectCfg.InitialStateCfg(pos=(0.4, 0.0, -0.013), rot=(0.0, 0.0, 0.0, 1.0)),
)


def _dynamic_task_asset_cfg(prim_path: str, usd_path: str, mass: float) -> RigidObjectCfg:
    """Create a stable dynamic held-asset configuration.

    Args:
        prim_path: Scene prim path for the held object.
        usd_path: Source USD path.
        mass: Nominal held-object mass [kg].

    Returns:
        Dynamic rigid-object configuration with the NIST contact contract.
    """
    return RigidObjectCfg(
        prim_path=prim_path,
        spawn=NISTUsdFileCfg(
            usd_path=usd_path,
            mesh_collision_props=[
                sim_utils.UsdPhysicsMeshCollisionCfg(mesh_approximation_name="none"),
                NewtonSDFCollisionCfg(sdf_max_resolution=256),
            ],
            rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(kinematic_enabled=False),
            mass_props=sim_utils.MassCfg(mass=mass),
            collision_props=NewtonCollisionCfg(contact_margin=0.0, contact_gap=0.005),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.4, 0.0, 0.05), rot=(0.0, 0.0, 0.0, 1.0)),
    )


ROD_16MM_DYNAMIC_CFG = _dynamic_task_asset_cfg("{ENV_REGEX_NS}/Rod", ROD_16MM_USD, 0.0788)
RECTANGULAR_PEG_16MM_DYNAMIC_CFG = _dynamic_task_asset_cfg(
    "{ENV_REGEX_NS}/RectangularPeg16MM", RECTANGULAR_PEG_16MM_USD, 0.019
)
CONNECTOR_WATERPROOF_PLUG_DYNAMIC_CFG = _dynamic_task_asset_cfg(
    "{ENV_REGEX_NS}/ConnectorWaterproofPlug", CONNECTOR_WATERPROOF_PLUG_USD, 0.05
)
CONNECTOR_BNC_PLUG_DYNAMIC_CFG = _dynamic_task_asset_cfg(
    "{ENV_REGEX_NS}/ConnectorBNCPlug", CONNECTOR_BNC_PLUG_USD, 0.05
)
GEAR_MEDIUM_DYNAMIC_CFG = _dynamic_task_asset_cfg("{ENV_REGEX_NS}/GearMedium", GEAR_MEDIUM_USD, 0.012)

BOLT_M16_CFG = RigidObjectCfg(
    prim_path="{ENV_REGEX_NS}/Bolt",
    spawn=NISTUsdFileCfg(
        usd_path=BOLT_M16_USD,
        mesh_collision_props=[
            sim_utils.UsdPhysicsMeshCollisionCfg(mesh_approximation_name="none"),
            NewtonSDFCollisionCfg(sdf_max_resolution=256),
        ],
        rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(kinematic_enabled=True),
        mass_props=sim_utils.MassCfg(mass=0.05),
        collision_props=NewtonCollisionCfg(contact_margin=0.0, contact_gap=0.005),
    ),
    init_state=RigidObjectCfg.InitialStateCfg(pos=(0.4, 0.0, 0.0), rot=(0.0, 0.0, 0.0, 1.0)),
)

NUT_M16_DYNAMIC_CFG = _dynamic_task_asset_cfg("{ENV_REGEX_NS}/Nut", NUT_M16_USD, 0.03)
