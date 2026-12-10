# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Add an exact separating-axis (SAT) culling pass to Newton's mesh-triangle contact path.

A mesh-triangle vs BOX/CONVEX_MESH candidate is dropped before the narrow phase when a separating axis puts the
triangle farther from the shape's oriented bounding box than the pair's contact threshold. The box contains the
shape, so a dropped pair could not have produced a contact.

Axes: the box's three axes and the triangle normal, plus (by default) the nine edge x box-axis cross products.
``NEWTON_SAT_EDGE_AXES=0`` (read at import) tests only the four face axes; the OmniReset peg task requires it.

Edits the installed Newton package in place; idempotent; refuses to run if the code it patches has changed.
Usage::

    python scripts_v2/tools/patch_newton_sat.py [NEWTON_PACKAGE_DIR]
"""

import importlib.util
import os
import stat
import sys
from pathlib import Path

root = (
    Path(sys.argv[1]) if len(sys.argv) > 1 else Path(importlib.util.find_spec("newton").submodule_search_locations[0])
)
npf = root / "_src/geometry/narrow_phase.py"
cr = root / "_src/geometry/contact_reduction_global.py"
MARK = "# SAT-MIDPHASE-PATCH"

for _f in (npf, cr):
    os.chmod(_f, os.stat(_f).st_mode | stat.S_IWUSR)


def sub(text, old, new, path):
    n = text.count(old)
    assert n == 1, f"{path}: expected 1 match, found {n}: {old[:80]!r}"
    return text.replace(old, new)


u = cr.read_text()
HELPER = '''
# SAT-MIDPHASE-PATCH
import os as _sat_os
ENABLE_SAT_COMPACT = True  # also tells UWLab task code that this patch is installed
SAT_EDGE_AXES = _sat_os.environ.get("NEWTON_SAT_EDGE_AXES", "1") == "1"


@wp.func
def _sat_world_triangle_far(p0: wp.vec3, e1: wp.vec3, e2: wp.vec3, c: wp.vec3, rot: wp.mat33, h: wp.vec3, t: float) -> bool:
    """True if an OBB axis or the triangle normal separates triangle (p0, p0+e1, p0+e2) from the OBB by > t."""
    q0 = p0 - c
    q1 = q0 + e1
    q2 = q0 + e2
    for k in range(3):
        ax = wp.vec3(rot[0, k], rot[1, k], rot[2, k])
        d0 = wp.dot(ax, q0)
        d1 = wp.dot(ax, q1)
        d2 = wp.dot(ax, q2)
        lim = h[k] + t
        if wp.min(wp.min(d0, d1), d2) > lim:
            return True
        if wp.max(wp.max(d0, d1), d2) < -lim:
            return True
    n = wp.cross(e1, e2)
    nl = wp.length(n)
    if nl > 1.0e-20:
        n = n / nl
        r = (wp.abs(wp.dot(n, wp.vec3(rot[0, 0], rot[1, 0], rot[2, 0]))) * h[0]
             + wp.abs(wp.dot(n, wp.vec3(rot[0, 1], rot[1, 1], rot[2, 1]))) * h[1]
             + wp.abs(wp.dot(n, wp.vec3(rot[0, 2], rot[1, 2], rot[2, 2]))) * h[2])
        s = -wp.dot(n, q0)
        if s - r > t:
            return True
        if s + r < -t:
            return True
    if wp.static(SAT_EDGE_AXES):
        # 9 edge x OBB-axis cross products (completes the 13-axis triangle/box SAT); still exact, distance along a
        # unit axis lower-bounds the Euclidean distance.
        for ei in range(3):
            e = e1
            if ei == 1:
                e = e2 - e1
            elif ei == 2:
                e = e2
            for k in range(3):
                ax = wp.cross(e, wp.vec3(rot[0, k], rot[1, k], rot[2, k]))
                al = wp.length(ax)
                if al > 1.0e-12:
                    ax = ax / al
                    d0 = wp.dot(ax, q0)
                    d1 = wp.dot(ax, q1)
                    d2 = wp.dot(ax, q2)
                    rr = (wp.abs(wp.dot(ax, wp.vec3(rot[0, 0], rot[1, 0], rot[2, 0]))) * h[0]
                          + wp.abs(wp.dot(ax, wp.vec3(rot[0, 1], rot[1, 1], rot[2, 1]))) * h[1]
                          + wp.abs(wp.dot(ax, wp.vec3(rot[0, 2], rot[1, 2], rot[2, 2]))) * h[2])
                    if wp.min(wp.min(d0, d1), d2) > rr + t:
                        return True
                    if wp.max(wp.max(d0, d1), d2) < -(rr + t):
                        return True
    return False


@wp.kernel(enable_backward=False, module="unique")
def sat_compact_triangle_pairs_kernel(
    shape_types: wp.array[int],
    shape_data: wp.array[wp.vec4],
    shape_transform: wp.array[wp.transform],
    shape_source: wp.array[wp.uint64],
    shape_collision_aabb_lower: wp.array[wp.vec3],
    shape_collision_aabb_upper: wp.array[wp.vec3],
    shape_gap: wp.array[float],
    pairs_in: wp.array[wp.vec3i],
    count_in: wp.array[int],
    total_num_threads: int,
    pairs_out: wp.array[wp.vec3i],
    count_out: wp.array[int],
):
    """Copy triangle pairs to pairs_out, dropping mesh-triangle vs box/convex pairs that an exact
    separating axis puts farther apart than the pair's contact threshold (cannot make a contact)."""
    tid = wp.tid()
    n = count_in[0]
    for i in range(tid, n, total_num_threads):
        if i >= pairs_in.shape[0]:
            break
        triple = pairs_in[i]
        sa = triple[0]
        sb = triple[1]
        keep = True
        tb = shape_types[sb]
        if shape_types[sa] == GeoType.MESH and (tb == GeoType.BOX or tb == GeoType.CONVEX_MESH):
            da = shape_data[sa]
            tri, v0 = get_triangle_shape_from_mesh(shape_source[sa], wp.vec3(da[0], da[1], da[2]), shape_transform[sa], triple[2])
            X_b = shape_transform[sb]
            q_b = wp.transform_get_rotation(X_b)
            lo_b = shape_collision_aabb_lower[sb]
            hi_b = shape_collision_aabb_upper[sb]
            c_b = wp.transform_get_translation(X_b) + wp.quat_rotate(q_b, 0.5 * (lo_b + hi_b))
            t = shape_gap[sa] + shape_gap[sb] + da[3] + shape_data[sb][3] + 1.0e-5
            if _sat_world_triangle_far(v0, tri.scale, tri.auxiliary, c_b, wp.quat_to_matrix(q_b), 0.5 * (hi_b - lo_b), t):
                keep = False
        if keep:
            j = wp.atomic_add(count_out, 0, 1)
            if j < pairs_out.shape[0]:
                pairs_out[j] = triple


@wp.kernel(enable_backward=False, module="unique")
def mesh_triangle_contacts_to_reducer_kernel(
'''
if MARK in u:
    print("already patched", cr)
else:
    u = sub(
        u,
        '\n@wp.kernel(enable_backward=False, module="unique")\ndef mesh_triangle_contacts_to_reducer_kernel(\n',
        HELPER,
        cr,
    )
    cr.write_text(u)
    print("patched", cr)

t = npf.read_text()
if "sat_compact_triangle_pairs_kernel" in t:
    print("compaction already patched", npf)
else:
    t = sub(
        t,
        "from ..geometry.contact_reduction_global import (\n",
        "from ..geometry.contact_reduction_global import (\n    ENABLE_SAT_COMPACT,\n   "
        " sat_compact_triangle_pairs_kernel,\n",
        npf,
    )
    t = sub(
        t,
        """            self.triangle_pairs = (
                wp.zeros(max_triangle_pairs, dtype=wp.vec3i, device=device) if has_meshes or has_heightfields else None
            )
""",
        """            self.triangle_pairs = (
                wp.zeros(max_triangle_pairs, dtype=wp.vec3i, device=device) if has_meshes or has_heightfields else None
            )
            self._sat_pairs = (
                wp.zeros(max_triangle_pairs, dtype=wp.vec3i, device=device)
                if ENABLE_SAT_COMPACT and (has_meshes or has_heightfields)
                else None
            )
            self._sat_count = wp.zeros(1, dtype=int, device=device)
""",
        npf,
    )
    t = sub(
        t,
        """                # Mesh/heightfield-triangle contacts → same global reducer
                wp.launch(
                    kernel=mesh_triangle_contacts_to_reducer_kernel,""",
        """                # Mesh/heightfield-triangle contacts → same global reducer
                tri_pairs_in, tri_count_in = self.triangle_pairs, self.triangle_pairs_count
                if self._sat_pairs is not None:
                    self._sat_count.zero_()
                    wp.launch(
                        kernel=sat_compact_triangle_pairs_kernel,
                        dim=self.total_num_threads,
                        inputs=[shape_types, shape_data, shape_transform, shape_source, shape_collision_aabb_lower,
                                shape_collision_aabb_upper, shape_gap, self.triangle_pairs, self.triangle_pairs_count,
                                self.total_num_threads],
                        outputs=[self._sat_pairs, self._sat_count],
                        device=device,
                        record_tape=False,
                    )
                    tri_pairs_in, tri_count_in = self._sat_pairs, self._sat_count
                wp.launch(
                    kernel=mesh_triangle_contacts_to_reducer_kernel,""",
        npf,
    )
    k0 = t.index("kernel=mesh_triangle_contacts_to_reducer_kernel,")
    head, tail = t[:k0], t[k0:]
    tail = (
        sub(
            tail[:1500],
            """                        self.triangle_pairs,
                        self.triangle_pairs_count,
                        reducer_data,""",
            """                        tri_pairs_in,
                        tri_count_in,
                        reducer_data,""",
            npf,
        )
        + tail[1500:]
    )
    npf.write_text(head + tail)
    print("compaction patched", npf)
