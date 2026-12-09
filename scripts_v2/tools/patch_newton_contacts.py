# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Fix three mesh-contact defects in Newton that the NIST tasks require.

1. ``collision_core._mesh_triangle_is_front_facing_local`` drops a mesh triangle whenever the convex
   shape's *center* is behind the triangle plane. A convex shape (e.g. a gripper pad hull) can cross a
   face while its center is behind it, so real contacts are lost. Reject only when the whole query
   bounds lie behind the plane (support point of the query AABB).
2. ``contact_reduction_global`` repeats the same center-based back-face cull for mesh triangles in the
   reducer; it is removed (heightfield prisms keep their extruded support handling).
3. ``sdf_contact`` reports mesh-vs-SDF contact points halfway between the triangle sample and the SDF
   surface; report them on the triangle (``point_world - 0.5 * dist * direction_world``).

Without these, lost gripper contacts keep the NIST rectangular peg from learning the in-air grasp reset family.

Edits the installed package in place; idempotent; refuses to run if the code it patches has changed.
Compatible with ``patch_newton_sat.py`` (either order). Usage::

    python scripts_v2/tools/patch_newton_contacts.py [NEWTON_PACKAGE_DIR]
"""

import importlib.util
import os
import stat
import sys
from pathlib import Path

MARK = "# CONTACT-FIX-PATCH"
root = (
    Path(sys.argv[1]) if len(sys.argv) > 1 else Path(importlib.util.find_spec("newton").submodule_search_locations[0])
)
geo = root / "_src/geometry"

EDITS = {
    "collision_core.py": [
        (
            (
                "    center_in_bvh: wp.vec3,\n    tri_idx: int,\n) -> bool:\n"
                '    """Check triangle winding against a point in unscaled mesh-local space."""\n'
            ),
            (
                "    query_lower: wp.vec3,\n    query_upper: wp.vec3,\n    tri_idx: int,\n) -> bool:\n"
                f'    """Reject only when the entire query bounds lie behind the triangle plane."""  {MARK}\n'
            ),
        ),
        (
            "    center_dist = wp.dot(face_normal, center_in_bvh - v0)\n    return not (center_dist < 0.0)\n",
            (
                "    # A shape origin or center may be behind a face while the convex shape\n"
                "    # intersects it. The query AABB includes the full support bounds and margin.\n"
                "    # Its support point gives a conservative front-halfspace rejection test.\n"
                "    support = wp.vec3(0.0)\n"
                "    for axis in range(3):\n"
                "        support[axis] = query_upper[axis]\n"
                "        if face_normal[axis] < 0.0:\n"
                "            support[axis] = query_lower[axis]\n"
                "    max_signed_distance = wp.dot(face_normal, support - v0)\n"
                "    return not (max_signed_distance < 0.0)\n"
            ),
        ),
        (
            "if tri_index >= 0 and not _mesh_triangle_is_front_facing_local(mesh_id, center_in_bvh, tri_index):",
            (
                "if tri_index >= 0 and not _mesh_triangle_is_front_facing_local(mesh_id, aabb_lower, aabb_upper,"
                " tri_index):"
            ),
        ),
        (
            "if tri_index >= 0 and _mesh_triangle_is_front_facing_local(mesh_id, center_in_bvh, tri_index):",
            "if tri_index >= 0 and _mesh_triangle_is_front_facing_local(mesh_id, aabb_lower, aabb_upper, tri_index):",
        ),
    ],
    "contact_reduction_global.py": [
        (
            (
                "        # Back-face culling: skip when the convex center is behind the\n"
                "        # triangle face. TRIANGLE_PRISM (heightfields) handles this\n"
                "        # through its extruded support function.\n"
                "        if shape_data_a.shape_type == int(GeoTypeEx.TRIANGLE):\n"
                "            face_normal = wp.cross(shape_data_a.scale, shape_data_a.auxiliary)\n"
                "            center_dist = wp.dot(face_normal, pos_b - pos_a)\n"
                "            if center_dist < 0.0:\n"
                "                continue\n"
            ),
            (
                f"        # Mesh triangles already passed the conservative bounds/face-plane  {MARK}\n"
                "        # test in mesh_vs_convex_midphase. Do not repeat an origin-based test:\n"
                "        # a convex shape can cross the face while its origin lies behind it.\n"
                "        # Heightfield prisms retain their extruded support handling below.\n"
            ),
        ),
    ],
    "sdf_contact.py": [
        (
            "                                contact_data.contact_point_center = point_world\n",
            (
                "                                # The sample lies on the triangle, not halfway to the SDF surface. "
                f" {MARK}\n                                contact_data.contact_point_center = point_world - 0.5 * dist"
                " * direction_world\n"
            ),
        ),
    ],
}
# sdf_contact: two call sites pass point_world positionally right after (shape_a, shape_b,).
SDF_CALLS = (
    ("_export_and_reduce_contact_centered_two_spatial_depths(\n", 2),
    ("export_and_reduce_predictive_contact(\n", 2),
)

for name, edits in EDITS.items():
    path = geo / name
    text = path.read_text()
    if MARK in text:
        print(f"{name}: already patched")
        continue
    for old, new in edits:
        n = text.count(old)
        if n != 1:
            raise RuntimeError(f"{path}: expected 1 match, found {n}: {old[:80]!r}")
        text = text.replace(old, new)
    if name == "sdf_contact.py":
        for call, args_before in SDF_CALLS:
            hits = [i for i in range(len(text)) if text.startswith(call, i)]
            done = 0
            for i in reversed(hits):
                j = i + len(call)
                lines = text[j:].split("\n")
                # args are one per line: shape_a, shape_b, point_world
                if len(lines) > args_before and lines[args_before].strip() == "point_world,":
                    indent = lines[args_before][: len(lines[args_before]) - len(lines[args_before].lstrip())]
                    lines[args_before] = f"{indent}point_world - 0.5 * dist * direction_world,"
                    text = text[:j] + "\n".join(lines)
                    done += 1
            if done != 1:
                raise RuntimeError(f"{path}: expected 1 '{call.strip()}' call passing point_world, patched {done}")
    os.chmod(path, os.stat(path).st_mode | stat.S_IWUSR)
    path.write_text(text)
    print(f"{name}: patched")
