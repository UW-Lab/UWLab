# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Visual domain randomization authored in plain USD, for Kit-free renderers such as OVRTX.

* :class:`randomize_usd_appearance` (``prestartup``): one ``UsdPreviewSurface`` material per target prim, authored on
  env_0 and bound only on its visual geometry, with a random texture per process and target.
* :func:`randomize_appearance_per_env`: a new look per environment (tinted texture or solid color, roughness and
  metallic), written through the renderer into each environment's copy of the material.
* :class:`randomize_usd_dome_light` (``prestartup``): random HDRI, intensity, tint and rotation of the dome light,
  shared by all environments of a process.
"""

from __future__ import annotations

import numpy as np
import os
import random
import tempfile
import torch
import zlib
from typing import TYPE_CHECKING

from isaaclab.managers import EventTermCfg, ManagerTermBase

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


def _asset_subset(config_path: str, cache_subdir: str, count: int, seed: int) -> list[str]:
    """Download a fixed random subset of the cloud assets listed in an RGB recipe config."""
    import yaml

    from uwlab_assets import UWLAB_CLOUD_ASSETS_DIR

    from uwlab_tasks.manager_based.manipulation.omnireset.mdp import utils

    with open(config_path) as f:
        cloud = (yaml.safe_load(f) or {}).get("cloud", [])
    if not cloud or count <= 0:
        return []
    picks = random.Random(seed).sample(cloud, min(count, len(cloud)))
    urls = [p if p.startswith(("http://", "https://")) else f"{UWLAB_CLOUD_ASSETS_DIR}/{p}" for p in picks]
    return [p for p in utils._download_cloud_assets(urls, cache_subdir) if os.path.exists(p)]


def _generator(env, name: str) -> torch.Generator:
    """Generator on the environment's device, seeded from the environment seed, ``name`` and the process rank."""
    seed = int(env.cfg.seed or 0) + zlib.crc32(name.encode()) + int(os.environ.get("RANK", "0"))
    return torch.Generator(device=env.device).manual_seed(seed)


def _uniform(generator: torch.Generator, low, high, count: int) -> torch.Tensor:
    """``(count, channels)`` uniform draws between ``low`` and ``high``, each a scalar or one value per channel."""
    low = torch.as_tensor(low, dtype=torch.float32, device=generator.device).reshape(-1)
    high = torch.as_tensor(high, dtype=torch.float32, device=generator.device).reshape(-1)
    draws = torch.rand((count, low.numel()), generator=generator, device=generator.device)
    return low + (high - low) * draws


def _white_texture() -> str:
    path = os.path.join(tempfile.gettempdir(), "uwlab_kitless_dr_white.png")
    if not os.path.exists(path):
        from PIL import Image

        Image.new("RGB", (1, 1), (255, 255, 255)).save(path)
    return path


class randomize_usd_appearance(ManagerTermBase):
    """Per-environment random materials on target prims (see module docstring)."""

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        import isaaclab.sim as sim_utils
        from pxr import Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

        p = cfg.params
        self.texture_prob = float(p["texture_prob"])
        self.colors = p["color_range"]
        self.tint = p["texture_tint_range"]
        self.scale = p["texture_scale_range"]
        self.roughness = p["roughness_range"]
        self.metallic = p["metallic_range"]
        name = p["event_name"]
        self.rng = _generator(env, name)
        self.textures = _asset_subset(p["texture_config_path"], "textures", int(p["num_textures"]), seed=1)
        self.white = _white_texture()
        stage = sim_utils.SimulationContext.instance().stage
        self.shaders: list[list[tuple]] = []  # per env: (texture shader, surface shader, transform shader)
        self.relative: list[tuple[str, str, str]] = []  # env-relative (texture, surface, transform) shader paths
        self.missing: list[str] = []
        self.natives = None
        self.pending = True
        self.failed: set = set()
        for i in range(env.num_envs):
            per_env = []
            for k, target in enumerate(self._targets(env, i, p)):
                prim = stage.GetPrimAtPath(target)
                if not prim.IsValid():
                    self.missing.append(target)  # env_1..N under Kit-free replication: cloned from env_0
                    continue
                root = f"{target}/KitlessVisualDR_{name}"
                mat = UsdShade.Material.Define(stage, root)
                surf = UsdShade.Shader.Define(stage, root + "/Surface")
                surf.CreateIdAttr("UsdPreviewSurface")
                st = UsdShade.Shader.Define(stage, root + "/St")
                st.CreateIdAttr("UsdPrimvarReader_float2")
                st.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
                xf = UsdShade.Shader.Define(stage, root + "/Transform")
                xf.CreateIdAttr("UsdTransform2d")
                xf.CreateInput("in", Sdf.ValueTypeNames.Float2).ConnectToSource(st.ConnectableAPI(), "result")
                xf.CreateInput("scale", Sdf.ValueTypeNames.Float2)
                tex = UsdShade.Shader.Define(stage, root + "/Texture")
                tex.CreateIdAttr("UsdUVTexture")
                tex.CreateInput("file", Sdf.ValueTypeNames.Asset)
                tex.CreateInput("scale", Sdf.ValueTypeNames.Float4)
                tex.CreateInput("bias", Sdf.ValueTypeNames.Float4).Set((0.0, 0.0, 0.0, 0.0))
                tex.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
                tex.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
                tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(xf.ConnectableAPI(), "result")
                surf.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(
                    tex.ConnectableAPI(), "rgb"
                )
                surf.CreateInput("roughness", Sdf.ValueTypeNames.Float)
                surf.CreateInput("metallic", Sdf.ValueTypeNames.Float)
                mat.CreateSurfaceOutput().ConnectToSource(surf.ConnectableAPI(), "surface")
                # Bind the look only on visual geometry: Newton also resolves physics materials through all-purpose
                # bindings, so a look bound over a collision shape would replace its physics material. Meshes that
                # are both visible and colliders get a visual-only copy that carries the look.
                self._split_visible_colliders(prim, Usd, UsdGeom, UsdPhysics)
                visuals = self._collision_free_roots(prim, Usd, UsdGeom, UsdPhysics)
                for sub in visuals:
                    self._ensure_st(sub, Usd, UsdGeom, Sdf)
                    UsdShade.MaterialBindingAPI.Apply(sub)
                    UsdShade.MaterialBindingAPI(sub).Bind(mat, UsdShade.Tokens.strongerThanDescendants)
                if not visuals:
                    self.missing.append(target + " (no visual geometry)")
                per_env.append((tex, surf, xf))
                prefix = f"/World/envs/env_{i}"
                if root.startswith(prefix + "/"):
                    rel = root[len(prefix) :]
                    self.relative.append((rel + "/Texture", rel + "/Surface", rel + "/Transform"))
            self.shaders.append(per_env)
        print(
            f"[randomize_usd_appearance:{name}] {sum(map(len, self.shaders))} materials, {len(self.textures)} textures,"
            f" {len(self.missing)} prims not on the stage (replicated by the renderer)",
            flush=True,
        )
        self(env, None, **self.cfg.params)
        # One texture per process and target; per-environment variation comes from per_env().
        if self.textures:
            textures = [tex for per_env in self.shaders for tex, _, _ in per_env]
            picks = torch.randint(len(self.textures), (len(textures),), generator=self.rng, device=self.rng.device)
            for tex, pick in zip(textures, picks.tolist()):
                tex.GetInput("file").Set(Sdf.AssetPath(self.textures[pick]))

    def _native_renderers(self, env):
        """Native OVRTX renderers that own cloned scenes, or None while they are not initialized yet."""
        natives = {}
        for sensor in env.scene.sensors.values():
            renderer = getattr(sensor, "_renderer", None)
            if renderer is None or type(renderer).__name__ != "OVRTXRenderer":
                continue
            if getattr(renderer, "_use_ovstage", False):
                return []  # OVStage scenes are not written here
            backend = getattr(renderer, "backend", None)
            if backend is None or not getattr(renderer, "_initialized_scene", False):
                return None
            natives[id(backend.renderer)] = backend.renderer
        return list(natives.values())

    def per_env(self, env: ManagerBasedEnv, env_ids: torch.Tensor | slice | None) -> None:
        """Write a random look for ``env_ids`` into each environment's cloned material (see module docstring)."""
        if self.natives is None:
            self.natives = self._native_renderers(env)
            if self.natives is None:
                return
            if self.natives:
                print(
                    f"[randomize_usd_appearance] per-environment looks on {len(self.natives)} OVRTX scene(s)",
                    flush=True,
                )
        if not self.natives or not self.relative:
            return
        if self.pending or env_ids is None or isinstance(env_ids, slice):
            ids = list(range(env.num_envs))
            self.pending = False
        else:
            ids = env_ids.tolist() if torch.is_tensor(env_ids) else list(env_ids)
        if not ids:
            return
        n, g = len(ids), self.rng
        one = torch.ones((n, 1), device=g.device)
        for tex_rel, surf_rel, xf_rel in self.relative:
            textured = torch.rand((n, 1), generator=g, device=g.device) < self.texture_prob
            tint = torch.cat((_uniform(g, *self.tint, n), one), dim=1)
            color = torch.cat((_uniform(g, *self.colors, n), torch.zeros_like(one)), dim=1)
            solid = torch.tensor([0.0, 0.0, 0.0, 1.0], device=g.device)
            scale = torch.where(textured, tint, solid).cpu().numpy()
            bias = torch.where(textured, torch.zeros_like(solid), color).cpu().numpy()
            uv = torch.where(textured, _uniform(g, *self.scale, n), one).expand(-1, 2).cpu().numpy()
            rough = _uniform(g, *self.roughness, n).flatten().cpu().numpy()
            metal = _uniform(g, *self.metallic, n).flatten().cpu().numpy()
            paths = {rel: [f"/World/envs/env_{i}{rel}" for i in ids] for rel in (tex_rel, surf_rel, xf_rel)}
            writes = (
                (tex_rel, "inputs:scale", scale),
                (tex_rel, "inputs:bias", bias),
                (xf_rel, "inputs:scale", uv),
                (surf_rel, "inputs:roughness", rough),
                (surf_rel, "inputs:metallic", metal),
            )
            for native in self.natives:
                for rel, attr, value in writes:
                    try:
                        native.write_attribute(paths[rel], attr, np.ascontiguousarray(value))
                    except Exception as err:  # noqa: BLE001 - keep training; report once
                        if (rel, attr) not in self.failed:
                            self.failed.add((rel, attr))
                            print(f"[randomize_usd_appearance] cannot write {attr} on {rel}: {err}", flush=True)

    @staticmethod
    def _ensure_st(root, Usd, UsdGeom, Sdf, tile: float = 0.3) -> None:
        """Give UV-less visual meshes planar ``st`` texture coordinates (one texture tile per ``tile`` meters).

        Most task meshes carry no UVs, so a ``UsdUVTexture`` reading ``st`` samples one texel and every textured
        surface renders as a flat color. Meshes inside instances cannot be edited and keep their flat look.
        """
        cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
        for prim in Usd.PrimRange(root):
            if not prim.IsA(UsdGeom.Mesh) or prim.IsInstanceProxy():
                continue
            api = UsdGeom.PrimvarsAPI(prim)
            if api.HasPrimvar("st"):
                continue
            points = UsdGeom.Mesh(prim).GetPointsAttr().Get()
            if not points:
                continue
            lo = [min(p[k] for p in points) for k in range(3)]
            hi = [max(p[k] for p in points) for k in range(3)]
            span = [max(hi[k] - lo[k], 1e-9) for k in range(3)]
            a, b = sorted(range(3), key=lambda k: -span[k])[:2]
            world = cache.ComputeWorldBound(prim).ComputeAlignedRange().GetSize()
            # local units -> meters via the world bound of the largest axis, then tiles
            scale = max(world[k] for k in range(3)) / max(span) / tile
            st = [((p[a] - lo[a]) * scale, (p[b] - lo[b]) * scale) for p in points]
            api.CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex).Set(st)

    @staticmethod
    def _split_visible_colliders(prim, Usd, UsdGeom, UsdPhysics) -> list:
        """Give each visible collider mesh under ``prim`` a visual-only sibling copy and hide the collider.

        Only meshes outside instances are split (instance proxies cannot be edited). Returns the copies.
        """
        copies = []
        for mesh_prim in list(Usd.PrimRange(prim)):
            if (
                not mesh_prim.IsA(UsdGeom.Mesh)
                or mesh_prim.IsInstanceProxy()
                or not mesh_prim.HasAPI(UsdPhysics.CollisionAPI)
                or UsdGeom.Imageable(mesh_prim).ComputeVisibility() == UsdGeom.Tokens.invisible
                or mesh_prim.GetName().endswith("_dr_visual")
            ):
                continue
            src = UsdGeom.Mesh(mesh_prim)
            path = mesh_prim.GetPath().GetParentPath().AppendChild(mesh_prim.GetName() + "_dr_visual")
            dst = UsdGeom.Mesh.Define(mesh_prim.GetStage(), path)
            for name in (
                "points",
                "faceVertexCounts",
                "faceVertexIndices",
                "normals",
                "extent",
                "orientation",
                "doubleSided",
                "subdivisionScheme",
            ):
                attr = src.GetPrim().GetAttribute(name)
                if attr and attr.HasAuthoredValue():
                    copy = dst.GetPrim().CreateAttribute(name, attr.GetTypeName())
                    copy.Set(attr.Get())
                    if attr.GetMetadata("interpolation"):
                        copy.SetMetadata("interpolation", attr.GetMetadata("interpolation"))
            dst.AddTransformOp().Set(src.GetLocalTransformation())
            UsdGeom.Imageable(mesh_prim).MakeInvisible()
            copies.append(dst.GetPrim())
        return copies

    @staticmethod
    def _collision_free_roots(prim, Usd, UsdGeom, UsdPhysics) -> list:
        """Largest subtrees under ``prim`` with geometry but no collision prims (instances are searched through)."""

        def has(p, pred):
            return any(pred(q) for q in Usd.PrimRange(p, Usd.TraverseInstanceProxies()))

        def is_collision(q):
            return q.HasAPI(UsdPhysics.CollisionAPI)

        def is_geometry(q):
            return q.IsA(UsdGeom.Gprim)

        out, stack = [], [prim]
        while stack:
            p = stack.pop()
            if not has(p, is_geometry):
                continue
            if not has(p, is_collision):
                out.append(p)
            elif not p.IsInstance():
                stack.extend(p.GetChildren())
        return out

    @staticmethod
    def _targets(env, i: int, p: dict) -> list[str]:
        out = []
        for entity, sub in p["targets"]:
            if entity not in env.scene.keys():
                continue
            base = env.scene[entity].cfg.prim_path
            for pattern in ("{ENV_REGEX_NS}", "/World/envs/env_[^/]+", "/World/envs/env_.*"):
                base = base.replace(pattern, f"/World/envs/env_{i}")
            out.append(base + ("/" + sub if sub else ""))
        return out

    def __call__(
        self,
        env: ManagerBasedEnv,
        env_ids: torch.Tensor | slice | None,
        event_name: str,
        targets: list,
        texture_config_path: str,
        num_textures: int,
        texture_prob: float,
        color_range: tuple,
        texture_tint_range: tuple,
        texture_scale_range: tuple,
        roughness_range: tuple,
        metallic_range: tuple,
    ):
        # Parameters are read once in __init__; Isaac Lab validates them against this signature.
        from pxr import Gf, Sdf

        if env_ids is None or isinstance(env_ids, slice):  # prestartup passes slice(None)
            ids = range(env.num_envs)[env_ids or slice(None)]
        else:
            ids = env_ids.tolist() if torch.is_tensor(env_ids) else env_ids
        shaders = [shader for i in ids for shader in self.shaders[i]]
        n, g = len(shaders), self.rng
        if n == 0:
            return
        textured = (torch.rand(n, generator=g, device=g.device) < self.texture_prob).tolist()
        picks = torch.randint(max(len(self.textures), 1), (n,), generator=g, device=g.device).tolist()
        tint = _uniform(g, *self.tint, n).tolist()
        color = _uniform(g, *self.colors, n).tolist()
        uv = _uniform(g, *self.scale, n).flatten().tolist()
        rough = _uniform(g, *self.roughness, n).flatten().tolist()
        metal = _uniform(g, *self.metallic, n).flatten().tolist()
        for k, (tex, surf, xf) in enumerate(shaders):
            if self.textures and textured[k]:
                tex.GetInput("file").Set(Sdf.AssetPath(self.textures[picks[k]]))
                rgb = tint[k]
                xf.GetInput("scale").Set(Gf.Vec2f(uv[k], uv[k]))
            else:
                tex.GetInput("file").Set(Sdf.AssetPath(self.white))
                rgb = color[k]
                xf.GetInput("scale").Set(Gf.Vec2f(1.0, 1.0))
            tex.GetInput("scale").Set(Gf.Vec4f(rgb[0], rgb[1], rgb[2], 1.0))
            surf.GetInput("roughness").Set(rough[k])
            surf.GetInput("metallic").Set(metal[k])


def randomize_appearance_per_env(
    env: ManagerBasedEnv, env_ids: torch.Tensor | None, appearance_term: str = "randomize_appearance"
) -> None:
    """Reset event: new per-environment looks for the resetting environments (see :class:`randomize_usd_appearance`).

    Environments keep the process-wide prestartup look until the renderer has built its scene (first render).
    """
    term = env.event_manager.get_term_cfg(appearance_term).func
    term.per_env(env, env_ids)


class randomize_usd_dome_light(ManagerTermBase):
    """Random HDRI, intensity, tint and rotation of a dome light (one light per stage)."""

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        import isaaclab.sim as sim_utils
        from pxr import UsdGeom, UsdLux

        p = cfg.params
        stage = sim_utils.SimulationContext.instance().stage
        prim = stage.GetPrimAtPath(p["light_path"])
        if not prim.IsValid() or not prim.IsA(UsdLux.DomeLight):
            raise RuntimeError(f"[randomize_usd_dome_light] no DomeLight at {p['light_path']}")
        self.light = UsdLux.DomeLight(prim)
        xf = UsdGeom.Xformable(prim)
        ops = [op for op in xf.GetOrderedXformOps() if op.GetOpName() == "xformOp:rotateZ:dr"]
        self.rotate = ops[0] if ops else xf.AddRotateZOp(opSuffix="dr")
        self.hdris = _asset_subset(p["hdri_config_path"], "hdris", int(p["num_hdris"]), seed=2)
        self.rng = _generator(env, p["light_path"])
        print(f"[randomize_usd_dome_light] {len(self.hdris)} HDRIs at {p['light_path']}", flush=True)
        self(env, None, **self.cfg.params)

    def __call__(
        self,
        env: ManagerBasedEnv,
        env_ids: torch.Tensor | slice | None,
        light_path: str,
        hdri_config_path: str,
        num_hdris: int,
        intensity_range: tuple,
        tint_range: tuple,
    ):
        from pxr import Gf, Sdf

        p, g = self.cfg.params, self.rng
        if self.hdris:
            pick = torch.randint(len(self.hdris), (1,), generator=g, device=g.device).tolist()[0]
            self.light.CreateTextureFileAttr().Set(Sdf.AssetPath(self.hdris[pick]))
        intensity, rotation = _uniform(g, (p["intensity_range"][0], 0.0), (p["intensity_range"][1], 360.0), 1)[
            0
        ].tolist()
        tint = _uniform(g, *p["tint_range"], 1)[0].tolist()
        self.light.GetIntensityAttr().Set(intensity)
        self.light.GetColorAttr().Set(Gf.Vec3f(tint[0], tint[1], tint[2]))
        self.rotate.Set(rotation)

    def resample(self, env: ManagerBasedEnv, env_ids: torch.Tensor | None) -> None:
        """Interval event: new intensity and rotation written into the OVRTX scene.

        OVRTX cannot swap the texture at runtime, so the HDRI image stays fixed per process.
        """
        natives = getattr(self, "natives", None)
        if natives is None:
            natives = randomize_usd_appearance._native_renderers(self, env)
            if natives is None:
                return
            self.natives = natives
        p = self.cfg.params
        low, high = (p["intensity_range"][0], 0.0), (p["intensity_range"][1], 360.0)
        intensity, rotation = np.ascontiguousarray(_uniform(self.rng, low, high, 1).cpu().numpy().T)
        path = [p["light_path"]]
        for native in natives:
            for attr, value in (("inputs:intensity", intensity), ("xformOp:rotateZ:dr", rotation)):
                try:
                    native.write_attribute(path, attr, value)
                except Exception as err:  # noqa: BLE001 - keep training; report once
                    if attr not in getattr(self, "failed", set()):
                        self.failed = getattr(self, "failed", set()) | {attr}
                        print(f"[randomize_usd_dome_light] cannot write {attr}: {err}", flush=True)


def resample_dome_light(
    env: ManagerBasedEnv, env_ids: torch.Tensor | None, light_term: str = "randomize_dome_light"
) -> None:
    """Interval event: redraw the dome light's intensity and rotation (see :meth:`randomize_usd_dome_light.resample`)."""
    env.event_manager.get_term_cfg(light_term).func.resample(env, env_ids)


def deactivate_asset_lights(env: ManagerBasedEnv, env_ids: torch.Tensor | None, asset_name: str) -> None:
    """Prestartup event: switch off the lights inside an asset's USD.

    The renderer copies an asset into every environment and a dome light reaches all of them, so a light inside an
    asset makes the images brighter the more environments a process holds.
    """
    import isaaclab.sim as sim_utils
    from pxr import Usd, UsdLux

    roots = sim_utils.find_matching_prims(env.scene[asset_name].cfg.prim_path)
    lights = [prim for root in roots for prim in Usd.PrimRange(root) if prim.HasAPI(UsdLux.LightAPI)]
    for prim in lights:
        prim.SetActive(False)
    print(f"[deactivate_asset_lights] {len(lights)} light(s) inside '{asset_name}' switched off", flush=True)


class randomize_camera_mount(ManagerTermBase):
    """Reset event: per-environment camera pose and focal-length jitter about the configured mount.

    A uniform position offset in the mount's parent frame, yaw/pitch/roll deltas (degrees) applied before the mount
    rotation, and a uniform focal length. The offset is written into the camera's Newton site and the focal length
    into the camera's per-environment intrinsics.
    """

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        self.camera = env.scene.sensors[cfg.params["camera_name"]]
        self.base = None
        self.rng = _generator(env, cfg.params["camera_name"])

    def __call__(
        self,
        env: ManagerBasedEnv,
        env_ids: torch.Tensor | slice | None,
        camera_name: str,
        position_delta: float,
        euler_delta_deg: float,
        focal_length_range: tuple,
    ):
        import math

        import warp as wp
        from isaaclab.utils.math import quat_from_euler_xyz, quat_mul

        cam = self.camera
        view = getattr(cam, "_view", None)
        if view is None or getattr(cam, "_ALL_INDICES", None) is None:
            return  # sensor not initialized yet; the first reset after startup applies it
        if self.base is None:
            pos, quat = view.get_local_poses()
            self.base = (
                wp.to_torch(pos.warp).clone().view(-1, 3),
                wp.to_torch(quat.warp).clone().view(-1, 4),
                wp.to_torch(
                    cam.data.intrinsic_matrices.warp
                    if hasattr(cam.data.intrinsic_matrices, "warp")
                    else cam.data.intrinsic_matrices
                )
                .clone()
                .view(-1, 3, 3),
            )
        if env_ids is None or isinstance(env_ids, slice):
            ids = torch.arange(env.num_envs, device=self.base[0].device)
        else:
            ids = torch.as_tensor(env_ids, device=self.base[0].device).long()
        if ids.numel() == 0:
            return
        n, dev = ids.numel(), self.base[0].device

        def uni(lo, hi, *shape):
            return torch.rand(*shape, generator=self.rng, device=dev) * (hi - lo) + lo

        pos = self.base[0][ids] + uni(-position_delta, position_delta, n, 3)
        d = math.radians(euler_delta_deg)
        delta = quat_from_euler_xyz(uni(-d, d, n), uni(-d, d, n), uni(-d, d, n))
        # quat_from_euler_xyz returns the orientation convention of this Isaac Lab (xyzw), as the site stores it
        quat = quat_mul(delta, self.base[1][ids])
        idx = wp.from_torch(ids.to(torch.int32))
        view.set_local_poses(
            wp.from_torch(pos.contiguous(), dtype=wp.vec3f), wp.from_torch(quat.contiguous(), dtype=wp.vec4f), idx
        )
        f0 = float(cam.cfg.spawn.focal_length)
        scale = uni(*focal_length_range, n) / f0
        k = self.base[2][ids].clone()
        k[:, 0, 0] *= scale
        k[:, 1, 1] *= scale
        cam.set_intrinsic_matrices(k, env_ids=ids)
