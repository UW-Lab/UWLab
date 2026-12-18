# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Package containing asset and sensor configurations."""

import http.client
import logging
import os
import toml
import urllib.error
import urllib.request
from urllib.parse import urlparse

from isaaclab.utils import assets as isaaclab_assets

logger = logging.getLogger(__name__)

# Conveniences to other module directories via relative paths
UWLAB_ASSETS_EXT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../"))
"""Path to the extension source directory."""
UWLAB_ASSETS_DATA_DIR = os.path.join(UWLAB_ASSETS_EXT_DIR, "data")
"""Path to the extension data directory."""
UWLAB_ASSETS_METADATA = toml.load(os.path.join(UWLAB_ASSETS_EXT_DIR, "config", "extension.toml"))
"""Extension metadata dictionary parsed from the extension.toml file."""

UWLAB_CLOUD_ASSETS_REPO = "https://huggingface.co/datasets/UW-Lab/uwlab-assets"
"""HuggingFace dataset repository holding the cloud assets."""

UWLAB_CLOUD_ASSETS_REVISION = "83860532010b2737aa80d6e8621235ee554186f0"  # branch isaaclab3
"""Pinned commit of :data:`UWLAB_CLOUD_ASSETS_REPO`.

Pinned rather than a branch name so that asset changes on HuggingFace are opt-in: bump this
constant deliberately when new assets or datasets are published. Isaac Lab 3.0
assets and compatible state checkpoints live on ``isaaclab3``; ``main`` keeps the Isaac Lab 2.x files.
"""

UWLAB_CLOUD_ASSETS_DIR = f"{UWLAB_CLOUD_ASSETS_REPO}/resolve/{UWLAB_CLOUD_ASSETS_REVISION}"

UWLAB_SGS_ASSETS_REVISION = "202aff03bdd671ffa3bb0e67a35bbe33c8522242"
UWLAB_SGS_ASSETS_DIR = f"{UWLAB_CLOUD_ASSETS_REPO}/resolve/{UWLAB_SGS_ASSETS_REVISION}"
"""NIST and calibrated UR7e assets on the sgs-nist-assets-lab31 branch."""


def _extract_revision_and_relative_path(url: str) -> tuple[str, str]:
    """Split a HuggingFace resolve URL into ``(revision, repo-relative path)``.

    Example:
        ``https://huggingface.co/datasets/UW-Lab/uwlab-assets/resolve/isaaclab3/Props/Custom/Peg/peg.usd``
        -> ``("isaaclab3", "Props/Custom/Peg/peg.usd")``
    """
    parsed = urlparse(url)
    parts = parsed.path.strip("/").split("/")
    try:
        idx = parts.index("resolve")
        return parts[idx + 1], "/".join(parts[idx + 2 :])
    except (ValueError, IndexError):
        return "", parsed.path.strip("/")


def _extract_relative_path(url: str) -> str:
    """Strip the HuggingFace resolve-URL prefix, returning the repo-relative path."""
    return _extract_revision_and_relative_path(url)[1]


def _urlretrieve_quiet(url: str, dest: str) -> None:
    """Download *url* to *dest* silently."""
    req = urllib.request.urlopen(url)
    chunk_size = 1 << 16  # 64 KiB
    with open(dest, "wb") as f:
        while True:
            chunk = req.read(chunk_size)
            if not chunk:
                break
            f.write(chunk)
    req.close()


def resolve_cloud_path(path: str) -> str:
    """Resolve a cloud asset path to a local file, downloading if needed.

    * Local paths (including already-cached files) are returned immediately.
    * HTTPS URLs are downloaded once to ``~/.cache/uwlab/assets/<revision>/<relative>``
      and the local cached path is returned on subsequent calls. The revision is part
      of the key so that bumping :data:`UWLAB_CLOUD_ASSETS_REVISION` never serves a
      file cached from another revision.
    * Downloads are atomic (write to a temp file, then ``os.rename``).
    """
    if not path.startswith(("http://", "https://")):
        return path

    revision, rel = _extract_revision_and_relative_path(path)
    cache_dir = os.path.join(os.path.expanduser("~"), ".cache", "uwlab", "assets", revision)
    local = os.path.join(cache_dir, rel)

    if os.path.isfile(local):
        return local

    os.makedirs(os.path.dirname(local), exist_ok=True)
    tmp = f"{local}.tmp.{os.getpid()}"
    try:
        logger.info(f"Downloading {rel} ...")
        _urlretrieve_quiet(path, tmp)
        os.rename(tmp, local)
    except Exception:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise

    return local


def _fetch_huggingface_without_ovstorage() -> None:
    """Download Hugging Face files with urllib inside Isaac Lab's asset mirror.

    Isaac Lab 3.1 fetches remote assets through OVStorage, whose HTTP backend rejects the redirect that
    Hugging Face answers for large files (HTTP 302 to its CDN), so USD assets and checkpoints are reported missing.
    """
    if not hasattr(isaaclab_assets, "_remote_copy"):  # earlier Isaac Lab: omni.client follows the redirect
        return
    stat, copy, read = isaaclab_assets._remote_stat, isaaclab_assets._remote_copy, isaaclab_assets._remote_read
    host = "https://huggingface.co/"

    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, *args, **kwargs):
            return None

    def remote_stat(url: str) -> dict | None:
        if not url.startswith(host):
            return stat(url)
        try:  # the answer before the redirect carries the file's hash and size
            response = urllib.request.build_opener(NoRedirect).open(urllib.request.Request(url, method="HEAD"))
        except urllib.error.HTTPError as error:
            if error.code not in (301, 302, 303, 307, 308):
                return None
            response = error
        except (OSError, http.client.HTTPException):  # unreachable, or a stale reference inside a USD
            return None
        headers = response.headers
        return {
            "hash": headers.get("x-linked-etag") or headers.get("etag") or "",
            "version": headers.get("x-repo-commit") or "",
            "size": int(headers.get("x-linked-size") or headers.get("content-length") or 0),
            "modified_time": "",
        }

    def remote_copy(url: str, target: str) -> None:
        if not url.startswith(host):
            return copy(url, target)
        try:
            _urlretrieve_quiet(url, target)
        except urllib.error.HTTPError as error:
            if error.code == 404:
                raise FileNotFoundError(f"Unable to find the file: {url}") from error
            raise RuntimeError(f"Unable to copy file: '{url}' ({error})") from error
        except http.client.HTTPException as error:
            raise FileNotFoundError(f"Unable to find the file: {url}") from error

    def remote_read(url: str) -> bytes:
        if not url.startswith(host):
            return read(url)
        try:
            with urllib.request.urlopen(url) as response:
                return response.read()
        except (urllib.error.HTTPError, http.client.HTTPException) as error:
            raise FileNotFoundError(f"Unable to find the file: {url}") from error

    isaaclab_assets._remote_stat, isaaclab_assets._remote_copy, isaaclab_assets._remote_read = (
        remote_stat,
        remote_copy,
        remote_read,
    )


_fetch_huggingface_without_ovstorage()


# Configure the module-level variables
__version__ = UWLAB_ASSETS_METADATA["package"]["version"]
