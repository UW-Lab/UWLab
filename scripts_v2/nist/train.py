# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Collect collision-checked SGS reset banks or train a symmetric point-cloud policy."""

import argparse
import hashlib
import json
import os
import sys
import traceback

# Kit forks during startup; multithreaded BLAS initialization can deadlock that fork.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from pathlib import Path

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", default="UW-Rod-Insert-Ur7e-v0")
parser.add_argument("--num_envs", type=int, default=128, help="Environments per GPU/rank")
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--distributed", action="store_true", help="Use torchrun rank-local devices")
parser.add_argument("--max_iterations", type=int, default=15000)
parser.add_argument("--buffer_size", type=int, default=32768)
parser.add_argument("--reset_bank", type=Path)
parser.add_argument("--collect_only", action="store_true")
parser.add_argument("--resume", type=Path, help="Checkpoint with actor, critic, optimizer and iteration")
parser.add_argument("--save_interval", type=int, default=200)
parser.add_argument("--output", type=Path, default=Path("logs/nist"))
parser.add_argument(
    "--physics_evidence_dir",
    type=Path,
    help=(
        "Directory for solver blow-up evidence (default: <output>/rank_<k>/physics). Long runs write thousands of"
        " small files; keep them out of an output directory that is synced or uploaded."
    ),
)
add_launcher_args(parser)
args = parser.parse_args()

import gymnasium as gym
import torch

from isaaclab.utils.io import dump_yaml
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
from isaaclab_tasks.utils import load_cfg_from_registry, parse_env_cfg

from uwlab_rl.rsl_rl.runner import AtomicOnPolicyRunner

import uwlab_tasks  # noqa: F401
from uwlab_tasks.manager_based.manipulation.nist.utils.training import rank_layout, size_collision_buffers


def main(cfg):
    layout = rank_layout(args.output, args.seed, args.num_envs)
    rank = layout["rank"]
    cfg.seed = layout["seed"]
    rank_output = layout["rank_output"]
    rank_output.mkdir(parents=True, exist_ok=True)
    print(
        "SGS_DISTRIBUTED " + json.dumps({k: str(v) if isinstance(v, Path) else v for k, v in layout.items()}),
        flush=True,
    )
    params = cfg.events.reset_positioning.params
    params["buffer_size"] = args.buffer_size
    args.output.mkdir(parents=True, exist_ok=True)
    if not args.collect_only and not args.resume and any(args.output.glob("model_*.pt")):
        raise FileExistsError(f"Training output already contains checkpoints: {args.output}")
    if args.reset_bank:
        bank = args.reset_bank.resolve()
        if bank.is_dir():
            bank = bank / f"rank_{rank}" / "reset_bank.pt"
        if layout["world_size"] > 1 and args.collect_only:
            bank = bank.with_name(f"{bank.stem}-rank{rank}{bank.suffix}")
        if args.collect_only:
            if bank.exists():
                raise FileExistsError(f"Reset bank already exists: {bank}")
            bank.parent.mkdir(parents=True, exist_ok=True)
            params["precollect_save_path"] = str(bank)
        else:
            if not bank.is_file():
                raise FileNotFoundError(bank)
            metadata = json.loads(bank.with_suffix(bank.suffix + ".json").read_text())
            if metadata["task"] != args.task:
                raise ValueError(f"Reset bank is for {metadata['task']}, not {args.task}")
            if metadata["sha256"] != hashlib.sha256(bank.read_bytes()).hexdigest():
                raise ValueError("Reset bank checksum does not match its manifest")
            params["buffer_size"] = metadata["size"]
            params["precollect_load_path"] = str(bank)
    else:
        if args.collect_only:
            raise ValueError("--collect_only requires --reset_bank")
        bank = rank_output / "reset_bank.pt"
        params["precollect_save_path"] = str(bank)
    cfg.physics_evidence_dir = str(
        args.physics_evidence_dir / rank_output.name if args.physics_evidence_dir else rank_output / "physics"
    )
    env = gym.make(args.task, cfg=cfg)
    try:
        # Include the collision schemas resolved during environment construction.
        dump_yaml(str(rank_output / "env.yaml"), env.unwrapped.cfg)
        obs, _ = env.reset()
        for key, value in obs.items():
            if isinstance(value, torch.Tensor) and not torch.isfinite(value).all():
                raise RuntimeError(f"Nonfinite observation: {key}")
        accumulator = env.unwrapped.event_manager.get_term_cfg("reset_positioning").func
        print(f"SGS_RESET_READY states={len(accumulator.buffer)} sgs={params['sgs']}", flush=True)
        if params.get("precollect_save_path"):
            states = accumulator.buffer.data[: len(accumulator.buffer)]
            if not torch.isfinite(states).all():
                raise RuntimeError("Reset bank contains nonfinite states")
            metadata = {
                "task": args.task,
                "seed": cfg.seed,
                "size": len(accumulator.buffer),
                "tag_names": accumulator.buffer.tag_names,
                "tag_counts": torch.bincount(accumulator.buffer.tags[: len(accumulator.buffer)]).tolist(),
                "joint_names": env.unwrapped.scene["robot"].joint_names,
                "sha256": hashlib.sha256(bank.read_bytes()).hexdigest(),
            }
            bank.with_suffix(bank.suffix + ".json").write_text(json.dumps(metadata, indent=2) + "\n")
        if args.collect_only:
            return
        agent = load_cfg_from_registry(args.task, "rsl_rl_cfg_entry_point")
        agent.seed = args.seed
        agent.logger = "tensorboard"
        agent.save_interval = min(args.save_interval, args.max_iterations)
        dump_yaml(str(rank_output / "agent.yaml"), agent)
        runner = AtomicOnPolicyRunner(
            RslRlVecEnvWrapper(env), agent.to_dict(), log_dir=str(args.output), device=cfg.sim.device
        )
        if args.resume:
            runner.load(str(args.resume.resolve()), map_location=cfg.sim.device)
        # RSL-RL stores the index of the last completed update and continues after it.
        done = 0 if runner.current_learning_iteration is None else runner.current_learning_iteration + 1
        if args.resume:
            print(f"SGS_RESUMED next_iteration={done}", flush=True)
        remaining = args.max_iterations - done
        if remaining > 0:
            runner.learn(num_learning_iterations=remaining, init_at_random_ep_len=True)
        for model in (runner.alg.actor, runner.alg.critic):
            if not all(torch.isfinite(p).all() for p in model.parameters()):
                raise RuntimeError("Nonfinite trained parameters")
        print("SGS_TRAINING_COMPLETE finite_parameters=true", flush=True)
    except BaseException:
        traceback.print_exc()
        sys.stderr.flush()
        if layout["world_size"] > 1:
            # Let torchrun stop peers instead of hanging in collective cleanup.
            os._exit(1)
        raise
    finally:
        env.close()
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()


if args.max_iterations < 1 or args.save_interval < 1:
    raise ValueError("Iterations and save interval must be positive")
if int(os.environ.get("WORLD_SIZE", "1")) > 1:
    args.device = f"cuda:{int(os.environ['LOCAL_RANK'])}"
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
cfg = parse_env_cfg(args.task, device=args.device, num_envs=args.num_envs)
print(f"SGS_COLLISION_CAPACITY triangle_pairs={size_collision_buffers(cfg)}", flush=True)
with launch_simulation(cfg, args):
    main(cfg)
