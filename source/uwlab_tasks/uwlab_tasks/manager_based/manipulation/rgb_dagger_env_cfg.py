# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""What an RGB DAgger environment adds to a task's training environment.

* :class:`TwoCameraRGBDAggerObservationsCfg`: the student's proprio and image groups and the pose targets, next to the
  teacher's observations.
* :class:`RGBDAggerSceneCfg`: the side and wrist cameras, the workspace curtains and the lights.
* :class:`VisualDREventsCfg`: the visual domain randomization (terms in :mod:`kitless_visual_dr`).
"""

from dataclasses import MISSING

import isaaclab.envs.mdp as base_mdp
import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ExposureCfg, TiledCameraCfg
from isaaclab.utils import configclass
from isaaclab_ov.renderers import OVRTXRendererCfg
from isaaclab_ppisp import PpispCfg, PpispProcessorCfg

from uwlab_tasks.manager_based.manipulation import kitless_visual_dr
from uwlab_tasks.manager_based.manipulation.nist.rel_osc_env_cfg import Sim2RealObservationsCfg
from uwlab_tasks.manager_based.manipulation.omnireset import mdp as task_mdp
from uwlab_tasks.manager_based.manipulation.omnireset.config.ur7e_robotiq_2f85.rgb_scene_cfg import (
    RESOURCES_DIR,
    RGBCameraSceneCfg,
)


def _rgb_obs_term(name: str) -> ObsTerm:
    return ObsTerm(
        func=task_mdp.process_image,
        params={
            "sensor_cfg": SceneEntityCfg(name),
            "data_type": "rgb",
            "process_image": True,
            "output_size": (224, 224),
        },
    )


def _relative_pose(target: SceneEntityCfg, root: SceneEntityCfg) -> ObsTerm:
    return ObsTerm(
        func=task_mdp.target_asset_pose_in_root_asset_frame,
        params={"target_asset_cfg": target, "root_asset_cfg": root, "rotation_repr": "axis_angle"},
    )


@configclass
class TwoCameraRGBDAggerObservationsCfg(Sim2RealObservationsCfg):
    """Point-cloud teacher plus side/wrist RGB student and pose targets."""

    @configclass
    class StudentProprioCfg(ObsGroup):
        prev_actions = ObsTerm(func=base_mdp.last_action)
        joint_pos = ObsTerm(
            func=base_mdp.joint_pos,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=["shoulder.*", "elbow.*", "wrist.*"])},
            clip=(-6.3, 6.3),
        )
        end_effector_pose = _relative_pose(SceneEntityCfg("robot", body_names="wrist_3_link"), SceneEntityCfg("robot"))

        def __post_init__(self) -> None:
            self.enable_corruption = True
            self.concatenate_terms = True
            self.history_length = 1

    @configclass
    class SideRGBCfg(ObsGroup):
        image = _rgb_obs_term("side_camera")

        def __post_init__(self) -> None:
            self.concatenate_terms = True  # no history buffer: images stay (N, C, H, W) for the CNN encoders

    @configclass
    class WristRGBCfg(ObsGroup):
        image = _rgb_obs_term("wrist_camera")

        def __post_init__(self) -> None:
            self.concatenate_terms = True  # no history buffer: images stay (N, C, H, W) for the CNN encoders

    @configclass
    class AuxTargetCfg(ObsGroup):
        insertive_in_wrist = _relative_pose(
            SceneEntityCfg("insertive_object"), SceneEntityCfg("robot", body_names="wrist_3_link")
        )
        receptive_in_wrist = _relative_pose(
            SceneEntityCfg("receptive_object"), SceneEntityCfg("robot", body_names="wrist_3_link")
        )
        insertive_in_receptive = _relative_pose(SceneEntityCfg("insertive_object"), SceneEntityCfg("receptive_object"))

        def __post_init__(self) -> None:
            self.enable_corruption = False
            self.concatenate_terms = True
            self.history_length = 1

    student_proprio: StudentProprioCfg = StudentProprioCfg()
    side_rgb: SideRGBCfg = SideRGBCfg()
    wrist_rgb: WristRGBCfg = WristRGBCfg()
    aux_target: AuxTargetCfg = AuxTargetCfg()

    def __post_init__(self) -> None:
        self.proprio.joint_pos.clip = (-6.3, 6.3)
        self.proprio.end_effector_pose.clip = (-4.0, 4.0)
        self.pointcloud.scene_pc.params["rod_cfg"] = SceneEntityCfg("insertive_object")
        self.pointcloud.scene_pc.params["board_cfg"] = SceneEntityCfg("receptive_object")
        self.pointcloud.scene_pc.clip = (-4.0, 4.0)
        for term_name, param_name, asset_name in (
            ("insertive_in_wrist", "target_asset_cfg", "insertive_object"),
            ("receptive_in_wrist", "target_asset_cfg", "receptive_object"),
            ("insertive_in_receptive", "target_asset_cfg", "insertive_object"),
            ("insertive_in_receptive", "root_asset_cfg", "receptive_object"),
        ):
            getattr(self.aux_target, term_name).params[param_name] = SceneEntityCfg(asset_name)


CAMERA_EXPOSURE_EV = -7.0
"""Fixed PPISP exposure offset [EV] of both cameras."""

WRIST_MOUNT_POSITION_DELTA = 0.003
"""Wrist-camera position jitter [m]; a larger one can put the camera inside its mount."""

_mounts = RGBCameraSceneCfg(num_envs=1, env_spacing=1.5)
_CURTAINS = ("curtain_left", "curtain_back", "curtain_right")

SIDE_CAMERA: TiledCameraCfg = _mounts.side_camera
"""Calibrated side camera, mounted on the robot root."""

WRIST_CAMERA: TiledCameraCfg = _mounts.wrist_camera
"""Calibrated wrist camera."""


def use_ovrtx(camera: TiledCameraCfg) -> None:
    """Render ``camera`` with OVRTX: shadows, a fixed exposure and its pose refreshed every step."""
    camera.renderer_cfg = OVRTXRendererCfg(enable_shadows=True)
    isp = PpispCfg()
    isp.inputs["exposureOffset"] = CAMERA_EXPOSURE_EV
    camera.tensor_processors = [PpispProcessorCfg(isp_cfg=isp)]
    camera.exposure = ExposureCfg(mode="neutral")  # PPISP applies its own exposure
    # OVRTX renders from the sensor's stored pose: refresh it every step so the wrist camera follows the gripper.
    camera.update_latest_camera_pose = True


def _curtain(name: str) -> AssetBaseCfg:
    """Visual-only copy of a workspace curtain."""
    src = getattr(_mounts, name)
    spawn = src.spawn.copy()
    spawn.rigid_props = None
    spawn.collision_props = None
    return AssetBaseCfg(
        prim_path=src.prim_path,
        spawn=spawn,
        init_state=AssetBaseCfg.InitialStateCfg(pos=src.init_state.pos, rot=src.init_state.rot),
    )


@configclass
class RGBDAggerSceneCfg:
    """Side and wrist cameras, the workspace curtains and the lights."""

    side_camera = SIDE_CAMERA.copy()
    wrist_camera = WRIST_CAMERA.copy()
    key_light = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/KeyLight",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.4, 0.0, 1.0)),
        spawn=sim_utils.DiskLightCfg(radius=0.4, intensity=2500.0),
    )
    """Disk light over the workspace, below the curtain tops so it stays inside its environment."""
    sun_light = AssetBaseCfg(
        prim_path="/World/sunLight",
        init_state=AssetBaseCfg.InitialStateCfg(rot=(0.0, 0.3007, 0.0, 0.9537)),
        spawn=sim_utils.DistantLightCfg(angle=5.0, intensity=250.0),
    )
    """Distant light from above the open front, for cast shadows."""
    curtain_left = _curtain("curtain_left")
    curtain_back = _curtain("curtain_back")
    curtain_right = _curtain("curtain_right")


def appearance_event(*objects: str) -> EventTerm:
    """Random looks on the wrist camera mount, inner fingers, table, curtains and the named task objects."""
    return EventTerm(
        func=kitless_visual_dr.randomize_usd_appearance,
        mode="prestartup",
        params={
            "event_name": "appearance",
            "targets": (
                [
                    ("robot", "robotiq_base_link/visuals/D415_to_Robotiq_Mount"),
                    ("robot", "left_inner_finger/visuals/mesh_1"),
                    ("robot", "right_inner_finger/visuals/mesh_1"),
                    ("table", None),
                ]
                + [(n, None) for n in _CURTAINS]
                + [(n, None) for n in objects]
            ),
            "texture_config_path": str(RESOURCES_DIR / "texture_paths.yaml"),
            "num_textures": 64,
            "texture_prob": 0.5,
            "color_range": ((0.0, 0.0, 0.0), (1.0, 1.0, 1.0)),
            "texture_tint_range": ((0.6, 0.6, 0.6), (1.0, 1.0, 1.0)),
            "texture_scale_range": (0.7, 5.0),
            "roughness_range": (0.2, 1.0),
            "metallic_range": (0.0, 0.8),
        },
    )


def dome_light_event(light_path: str) -> EventTerm:
    """Random HDRI, intensity, tint and rotation of the dome light at ``light_path``, the scene's ambient light."""
    return EventTerm(
        func=kitless_visual_dr.randomize_usd_dome_light,
        mode="prestartup",
        params={
            "light_path": light_path,
            "hdri_config_path": str(RESOURCES_DIR / "hdri_paths.yaml"),
            "num_hdris": 16,
            "intensity_range": (100.0, 400.0),
            "tint_range": ((0.8, 0.8, 0.8), (1.0, 1.0, 1.0)),
        },
    )


def _camera_mount_event(name: str, position_delta: float, euler_delta_deg: float, focal_delta: float) -> EventTerm:
    focal = float(getattr(_mounts, name).spawn.focal_length)
    return EventTerm(
        func=kitless_visual_dr.randomize_camera_mount,
        mode="reset",
        params={
            "camera_name": name,
            "position_delta": position_delta,
            "euler_delta_deg": euler_delta_deg,
            "focal_length_range": (focal - focal_delta, focal + focal_delta),
        },
    )


@configclass
class VisualDREventsCfg:
    """Visual domain randomization: looks and sky light redrawn every 4 s, camera mounts jittered on reset."""

    remove_asset_lights = EventTerm(func=kitless_visual_dr.deactivate_asset_lights, mode="prestartup")
    """Dome lights inside the robot and part USDs add up across environments; the scene brings its own lights."""
    randomize_appearance: EventTerm = MISSING
    """Set with :func:`appearance_event` and the task's objects."""
    randomize_appearance_per_env = EventTerm(
        func=kitless_visual_dr.randomize_appearance_per_env,
        mode="interval",
        interval_range_s=(4.0, 4.0),
        params={"appearance_term": "randomize_appearance"},
    )
    randomize_dome_light: EventTerm = MISSING
    """Set with :func:`dome_light_event` and the scene's light."""
    resample_dome_light = EventTerm(
        func=kitless_visual_dr.resample_dome_light,
        mode="interval",
        interval_range_s=(4.0, 4.0),
        is_global_time=True,
        params={"light_term": "randomize_dome_light"},
    )
    randomize_side_camera_mount = _camera_mount_event("side_camera", 0.05, 2.0, 2.0)
    randomize_wrist_camera_mount = _camera_mount_event("wrist_camera", WRIST_MOUNT_POSITION_DELTA, 1.0, 1.0)
