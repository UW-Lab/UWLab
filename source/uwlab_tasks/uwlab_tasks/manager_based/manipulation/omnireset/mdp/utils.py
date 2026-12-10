# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import functools
import os
import shutil
import tempfile
import time
import torch
import yaml
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import PurePosixPath
from typing import TYPE_CHECKING
from urllib.parse import urlparse

import isaaclab.utils.math as math_utils
from isaaclab.utils.assets import retrieve_file_path

from uwlab_assets import _extract_relative_path, resolve_cloud_path

if TYPE_CHECKING:
    from isaaclab.assets import Articulation
    from isaaclab.sim import SimulationContext


def get_temp_dir(rank: int | None = None) -> str:
    """Get a user/job-specific temporary directory under /tmp/uwlab/.

    Creates a directory structure that avoids conflicts between users and jobs:
    /tmp/uwlab/{uid}/{job_id}/{rank}/

    Args:
        rank: Process rank (defaults to RANK env var or 0)

    Returns:
        Path to the temporary directory (created if it doesn't exist)
    """
    if rank is None:
        rank = int(os.getenv("RANK", "0"))

    uid = os.getuid()
    job_id = os.getenv("SLURM_JOB_ID") or os.getenv("PBS_JOBID") or "local"

    download_dir = os.path.join("/tmp", "uwlab", str(uid), str(job_id), f"rank_{rank}")
    os.makedirs(download_dir, mode=0o700, exist_ok=True)

    return download_dir


def safe_retrieve_file_path(url: str, download_dir: str | None = None) -> str:
    """Resolve a file path, downloading from the cloud if necessary.

    For HTTPS URLs and local paths the unified :func:`resolve_cloud_path`
    handles download + persistent caching.  Nucleus (``omniverse://``)
    paths still fall back to Isaac Lab's :func:`retrieve_file_path`.
    """
    if url.startswith(("http://", "https://")) or os.path.isfile(url):
        return resolve_cloud_path(url)

    # Nucleus / omni.client fallback
    if download_dir is None:
        download_dir = get_temp_dir()
    os.makedirs(download_dir, exist_ok=True)
    tmp_dir = tempfile.mkdtemp(dir=download_dir, prefix=".dl_")
    try:
        downloaded = retrieve_file_path(url, download_dir=tmp_dir)
        abs_tmp = os.path.abspath(tmp_dir)
        if not os.path.abspath(downloaded).startswith(abs_tmp + os.sep):
            return downloaded
        target = os.path.join(download_dir, os.path.basename(downloaded))
        os.rename(downloaded, target)
        return target
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


@functools.cache
def read_metadata_from_usd_directory(usd_path: str) -> dict:
    """Read metadata from metadata.yaml in the same directory as the USD file.

    Results are memoised per *usd_path* so each asset's metadata is
    downloaded and parsed at most once per process.
    """
    usd_dir = os.path.dirname(usd_path)
    metadata_path = os.path.join(usd_dir, "metadata.yaml")
    local_path = safe_retrieve_file_path(metadata_path, download_dir=get_temp_dir())
    with open(local_path) as f:
        metadata_file = yaml.safe_load(f)

    # Quaternions are (x, y, z, w); every asset must declare that convention.
    if metadata_file.get("quat_convention") != "xyzw":
        raise ValueError(
            f"{metadata_path} is not an Isaac Lab 3.0 metadata file (missing 'quat_convention: xyzw'); "
            "pin an asset revision with stamped metadata"
        )
    return metadata_file


def object_name_from_usd(usd_path: str) -> str:
    """Extract the canonical object name from a USD asset path.

    Uses the parent directory name, which is unique across the asset tree.
    Works identically for local paths and S3 URLs.

    Example: ``'.../Props/Custom/Peg/peg.usd'`` -> ``'Peg'``
    """
    return PurePosixPath(urlparse(usd_path).path).parent.name


def compute_pair_dir(*usd_paths: str) -> str:
    """Derive a human-readable directory name from one or more USD asset paths.

    Names are sorted alphabetically and joined with ``'__'``.

    Examples:
        Single object:  ``('...Peg/peg.usd',)`` -> ``'Peg'``
        Object pair:    ``('...Peg/peg.usd', '...PegHole/peg_hole.usd')`` -> ``'Peg__PegHole'``
    """
    return "__".join(sorted(object_name_from_usd(p) for p in usd_paths))


def _download_cloud_assets(cloud_urls: list[str], cache_subdir: str = "", num_workers: int = 8) -> list[str]:
    """Download cloud URLs to local cache, return local paths.

    Delegates to :func:`resolve_cloud_path` for each URL so all cloud
    assets share the same persistent cache and atomic-download logic.
    Downloads are parallelized with *num_workers* threads and a live
    progress line with elapsed time is printed.
    """
    n = len(cloud_urls)
    to_download = [u for u in cloud_urls if not os.path.isfile(_cached_local_path(u))]
    needs_download = len(to_download)

    if needs_download == 0:
        return [resolve_cloud_path(url) for url in cloud_urls]

    tag = cache_subdir or "cloud"
    print(f"[INFO] Downloading {needs_download}/{n} {tag} assets ({num_workers} workers) ...")
    t0 = time.monotonic()

    downloaded = 0
    futures = {}
    with ThreadPoolExecutor(max_workers=num_workers) as pool:
        for url in to_download:
            futures[pool.submit(resolve_cloud_path, url)] = url
        for future in as_completed(futures):
            future.result()
            downloaded += 1
            elapsed = time.monotonic() - t0
            rate = downloaded / elapsed
            eta = (needs_download - downloaded) / rate if rate > 0 else 0
            print(
                f"\r  [{downloaded}/{needs_download}] {elapsed:.0f}s elapsed, ~{eta:.0f}s remaining",
                end="",
                flush=True,
            )

    elapsed = time.monotonic() - t0
    print(f"\n[INFO] Finished downloading {needs_download} {tag} assets in {elapsed:.0f}s.")

    return [resolve_cloud_path(url) for url in cloud_urls]


def _cached_local_path(url: str) -> str:
    """Return the expected local cache path for a cloud URL without downloading."""
    rel = _extract_relative_path(url)
    return os.path.join(os.path.expanduser("~"), ".cache", "uwlab", "assets", rel)


# ---- OSC / script helpers (unscaled action = Cartesian delta) ----
def target_pose_to_action(
    ee_pos_b: torch.Tensor,
    ee_quat_b: torch.Tensor,
    target_pos: torch.Tensor,
    target_quat: torch.Tensor,
) -> torch.Tensor:
    """Compute arm action (6-DOF delta) so RelCartesianOSC tracks target pose.

    For Sysid env (unscaled action): action = delta_pose. Used by sysid/plot
    scripts that step the env with waypoint targets.
    """
    delta_pos = target_pos - ee_pos_b
    quat_err = math_utils.quat_mul(target_quat, math_utils.quat_inv(ee_quat_b))
    axis_angle = math_utils.axis_angle_from_quat(quat_err)
    return torch.cat([delta_pos, axis_angle], dim=-1)


def settle_robot(
    robot: "Articulation",
    sim: "SimulationContext",
    default_joint_pos: torch.Tensor,
    default_joint_vel: torch.Tensor,
    arm_joint_ids: list[int],
    sim_dt: float,
    headless: bool = True,
    settle_steps: int = 10,
) -> None:
    """Hard-reset settle: write desired state repeatedly, then final write without stepping."""
    for _ in range(settle_steps):
        robot.write_joint_state_to_sim(default_joint_pos, default_joint_vel)
        robot.write_data_to_sim()
        sim.step(render=not headless)
        robot.update(sim_dt)
    robot.write_joint_state_to_sim(default_joint_pos, default_joint_vel)
    robot.write_data_to_sim()
    robot.update(sim_dt)
