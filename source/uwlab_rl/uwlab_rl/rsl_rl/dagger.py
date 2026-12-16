# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""RGB DAgger on RSL-RL distillation.

The teacher is the PPO actor, loaded from its PPO checkpoint.
"""

import contextlib
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import deque
from tensordict import TensorDict
from typing import TYPE_CHECKING

from rsl_rl.algorithms import Distillation
from rsl_rl.models import CNNModel
from rsl_rl.modules import MLP
from rsl_rl.runners import DistillationRunner, OnPolicyRunner

from .runner import AtomicOnPolicyRunner, _restore_curriculum_state

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv
    from rsl_rl.env import VecEnv


def _freeze_batchnorm(module: nn.Module) -> None:
    """Replace every BatchNorm2d with a FrozenBatchNorm2d that keeps its (ImageNet) affine and running statistics."""
    from torchvision.ops import FrozenBatchNorm2d

    for name, child in module.named_children():
        if isinstance(child, nn.BatchNorm2d):
            frozen = FrozenBatchNorm2d(child.num_features, eps=child.eps)
            frozen.weight.copy_(child.weight.detach())
            frozen.bias.copy_(child.bias.detach())
            frozen.running_mean.copy_(child.running_mean)
            frozen.running_var.copy_(child.running_var)
            setattr(module, name, frozen)
        else:
            _freeze_batchnorm(child)


class ResNet18Encoder(nn.Module):
    """ImageNet ResNet18 trunk + linear projection for ``(N, 3, H, W)`` images in ``[0, 1]``."""

    def __init__(self, embed_dim: int = 128, pretrained_path: str = "") -> None:
        super().__init__()
        import torchvision.models as tvm
        import torchvision.transforms.v2 as T

        backbone = tvm.resnet18(weights=None)
        if pretrained_path.startswith(("http://", "https://")):  # downloaded once to the torch hub cache
            backbone.load_state_dict(
                torch.hub.load_state_dict_from_url(pretrained_path, map_location="cpu", weights_only=True)
            )
        elif pretrained_path:
            backbone.load_state_dict(torch.load(pretrained_path, map_location="cpu", weights_only=True))
        _freeze_batchnorm(backbone)
        self.backbone = nn.Sequential(*list(backbone.children())[:-1])
        self.proj = nn.Linear(512, embed_dim)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        # Kept out of the module tree so TorchScript/ONNX export only sees the encoder.
        self._augs = [
            T.Compose([
                T.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.05),
                T.GaussianBlur(kernel_size=5, sigma=(0.1, 2.0)),
                T.RandomGrayscale(p=0.05),
                T.GaussianNoise(mean=0.0, sigma=0.01, clip=True),
            ])
        ]
        # Interface expected by rsl_rl.models.CNNModel.
        self.output_dim = embed_dim
        self.output_channels = None

    @torch.jit.unused
    def _photometric(self, x: torch.Tensor) -> torch.Tensor:
        return self._augs[0](x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Augment only in gradient passes (rollouts run under torch.inference_mode), one draw per minibatch.
        if self.training and torch.is_grad_enabled():
            x = self._photometric(x)
        x = (x - self.mean) / self.std
        return torch.relu(self.proj(self.backbone(x).flatten(1)))


class ResNetCNNModel(CNNModel):
    """``CNNModel`` with one :class:`ResNet18Encoder` per image observation group, plus loss-only heads.

    * ``std_head``: linear map from the model latent (normalized 1D observations + image features) to a log std,
      clamped to ``[-5, 2]`` and initialized to ``log(init_std)``. It is supervised with the teacher's std and does
      not change how the model acts (acting uses the distribution's fixed std).
    * ``aux_heads``: one MLP per key in ``aux_keys`` that regresses that key's slice of the ``aux_obs_group``
      observation (equal width per key) from the image features only, so the encoders must localize the parts.
    """

    def __init__(
        self,
        obs: TensorDict,
        obs_groups: dict[str, list[str]],
        obs_set: str,
        output_dim: int,
        embed_dim: int = 128,
        encoder_pretrained_path: str = "",
        std_head_init: float = 0.1,
        aux_obs_group: str = "aux_target",
        aux_keys: tuple[str, ...] | list[str] = (),
        aux_hidden_dims: tuple[int, ...] | list[int] = (256, 128),
        **kwargs,
    ) -> None:
        image_groups = [g for g in obs_groups[obs_set] if obs[g].dim() == 4]
        encoders = {g: ResNet18Encoder(embed_dim, encoder_pretrained_path) for g in image_groups}
        kwargs.pop("cnn_cfg", None)
        super().__init__(obs, obs_groups, obs_set, output_dim, cnns=encoders, **kwargs)
        self.std_head = nn.Linear(self._get_latent_dim(), output_dim)
        nn.init.zeros_(self.std_head.weight)
        nn.init.constant_(self.std_head.bias, math.log(std_head_init))
        self.aux_obs_group, self.aux_keys, self.aux_heads = aux_obs_group, list(aux_keys), None
        if self.aux_keys:
            if aux_obs_group not in obs.keys():
                raise ValueError(f"aux_keys={self.aux_keys} but the observations have no '{aux_obs_group}' group")
            total = obs[aux_obs_group].shape[-1]
            if total % len(self.aux_keys):
                raise ValueError(f"'{aux_obs_group}' width {total} is not divisible by {len(self.aux_keys)} keys")
            self.aux_dim_per_key = total // len(self.aux_keys)
            activation = kwargs.get("activation", "elu")
            self.aux_heads = nn.ModuleDict(
                {k: MLP(self.cnn_latent_dim, self.aux_dim_per_key, list(aux_hidden_dims), activation) for k in aux_keys}
            )

    def forward_heads(self, obs: TensorDict) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        """One encoder pass: action mean, std-head std and auxiliary pose predictions."""
        latent = self.get_latent(obs)
        out = self.mlp(latent)
        mean = self.distribution.deterministic_output(out) if self.distribution is not None else out
        std = torch.exp(self.std_head(latent).clamp(-5.0, 2.0))
        aux = {}
        if self.aux_heads is not None:
            image_latent = latent[:, latent.shape[-1] - self.cnn_latent_dim :]
            aux = {k: head(image_latent) for k, head in self.aux_heads.items()}
        return mean, std, aux

    def aux_targets(self, obs: TensorDict) -> dict[str, torch.Tensor]:
        flat, d = obs[self.aux_obs_group], getattr(self, "aux_dim_per_key", 0)
        return {k: flat[..., i * d : (i + 1) * d] for i, k in enumerate(self.aux_keys)}


class DAggerSplit(Distillation):
    """Distillation with student-driven, teacher-driven and student-evaluation environment pools.

    The evaluation pool is left out of the loss. The loss on each training minibatch is
    ``sqrt(sum_i (mu_s - mu_t)_i^2 / sigma_t,i^2) + ||sigma_s - sigma_t|| + aux_coeff * sum_k mse(pose_k)``.

    Args (beyond :class:`rsl_rl.algorithms.Distillation`):
        num_mini_batches: Each epoch shuffles the training rows of the rollout and takes one gradient step per chunk.
        aux_coeff: Weight of the auxiliary pose loss (needs student ``aux_heads``).
    """

    def __init__(
        self,
        *args,
        num_mini_batches: int = 1,
        aux_coeff: float = 1.0,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.num_mini_batches = int(num_mini_batches)
        self.aux_coeff = float(aux_coeff)
        if getattr(self.student, "std_head", None) is None:
            raise ValueError("DAggerSplit's weighted loss needs a student with a std head (ResNetCNNModel)")

    def set_pools(self, student_mask: torch.Tensor, eval_mask: torch.Tensor, eval_stochastic: bool = True) -> None:
        self.eval_stochastic = eval_stochastic
        self.student_mask = student_mask.to(self.device).view(-1, 1)
        self.eval_mask = eval_mask.to(self.device).view(-1, 1)
        self.train_rows = ~eval_mask.to(self.device)
        self.episode_hook = None

    def act(self, obs: TensorDict) -> torch.Tensor:
        sampled = self.student(obs, stochastic_output=True).detach()
        mean = self.student.output_mean.detach()
        teacher = self.teacher(obs).detach()
        if self.episode_hook is not None:
            self.episode_hook.before_step()
        eval_actions = sampled if getattr(self, "eval_stochastic", True) else mean
        actions = torch.where(self.eval_mask, eval_actions, torch.where(self.student_mask, sampled, teacher))
        self.transition.actions = actions
        self.transition.privileged_actions = teacher
        self.transition.observations = obs
        return actions

    def process_env_step(
        self, obs: TensorDict, rewards: torch.Tensor, dones: torch.Tensor, extras: dict
    ) -> dict[str, torch.Tensor]:
        step_dict = super().process_env_step(obs, rewards, dones, extras)
        if self.episode_hook is not None:
            self.episode_hook.after_step(dones, extras)
        return step_dict

    def _losses(self, obs: TensorDict, teacher_mean: torch.Tensor) -> dict[str, torch.Tensor]:
        mean, std, aux = self.student.forward_heads(obs)
        losses = {}
        with torch.no_grad():
            self.teacher(obs, stochastic_output=True)
            teacher_std = self.teacher.output_std.detach()
        weights = teacher_std.clamp_min(1e-6).pow(-2)
        losses["behavior_mu"] = torch.sqrt((weights * (mean - teacher_mean) ** 2).sum(-1)).mean()
        losses["behavior_sigma"] = torch.norm(std - teacher_std, dim=-1).mean()
        losses["behavior"] = losses["behavior_mu"] + losses["behavior_sigma"]
        if aux:
            targets = self.student.aux_targets(obs)
            for k, pred in aux.items():
                losses[f"aux_{k}"] = F.mse_loss(pred, targets[k])
            losses["aux"] = sum(losses[f"aux_{k}"] for k in aux)
        return losses

    def update(self) -> tuple[dict[str, float], dict[str, float]]:
        """Minibatch behavior cloning on the training rows; the evaluation rows only report their losses."""
        self.num_updates += 1
        sums: dict[str, float] = {}
        counts: dict[str, int] = {}

        def add(prefix: str, losses: dict[str, torch.Tensor]) -> None:
            for k, v in losses.items():
                key = k.replace("behavior", f"behavior{prefix}") if k.startswith("behavior") else f"{k}{prefix}"
                sums[key] = sums.get(key, 0.0) + v.item()
                counts[key] = counts.get(key, 0) + 1

        # Shuffle training rows across all timesteps of the rollout.
        steps = self.storage.step if self.storage.step else self.storage.num_transitions_per_env
        n_envs = self.train_rows.numel()
        all_obs = self.storage.observations[:steps].flatten(0, 1)
        all_target = self.storage.privileged_actions[:steps].flatten(0, 1)
        offsets = (torch.arange(steps, device=self.device) * n_envs).view(-1, 1)
        train_idx = (offsets + self.train_rows.nonzero().view(1, -1)).view(-1)
        eval_idx = (offsets + (~self.train_rows).nonzero().view(1, -1)).view(-1)
        for _ in range(self.num_learning_epochs):
            chunks = train_idx[torch.randperm(train_idx.numel(), device=train_idx.device)].chunk(self.num_mini_batches)
            for rows in chunks:
                with torch.amp.autocast(  # type: ignore
                    device_type=torch.device(self.device).type,
                    enabled=self.use_mixed_precision,
                    dtype=torch.bfloat16,
                ):
                    losses = self._losses(all_obs[rows], all_target[rows])
                    loss = losses["behavior"] + self.aux_coeff * losses.get("aux", 0.0)
                self.optimizer.zero_grad()
                loss.backward()
                if self.is_multi_gpu:
                    self.reduce_parameters()
                if self.max_grad_norm:
                    # Only the action MLP is clipped; the image encoders and loss-only heads are not.
                    nn.utils.clip_grad_norm_(self.student.mlp.parameters(), self.max_grad_norm)
                self.optimizer.step()
                add("", losses)
            if eval_idx.numel():
                with torch.no_grad():
                    for rows in eval_idx.chunk(max(1, self.num_mini_batches)):
                        add("_eval", self._losses(all_obs[rows], all_target[rows]))
        self.student.update_normalization(all_obs[train_idx])  # type: ignore
        self.storage.clear()
        out = {k: sums[k] / counts[k] for k in sums}
        out.setdefault("behavior_eval", 0.0)
        stats = {"Optimizer/learning_rate": self.learning_rate}
        if self.student.distribution is not None:
            stats["Model/mean_policy_std"] = self.student.output_std.mean().item()
        return out, stats


class _PoolSuccess:
    """Episode success per pool, read from the environment's success signal when episodes end."""

    POOLS = ("student_eval", "student_train", "teacher_train")

    def __init__(
        self,
        env: "ManagerBasedRLEnv",
        student_mask: torch.Tensor,
        eval_mask: torch.Tensor,
        distributed: bool,
        window: int = 1024,
    ) -> None:
        self.env, self.distributed = env, distributed
        self.pool_of = torch.full((len(eval_mask),), 2, dtype=torch.long)  # teacher_train
        self.pool_of[student_mask] = 1
        self.pool_of[eval_mask] = 0
        self.reset_term, self.names, self.tags = None, [], None
        for name in env.event_manager.active_terms.get("reset", []):
            func = env.event_manager.get_term_cfg(name).func
            if hasattr(func, "last_ended_success"):  # OmniReset MultiResetManager
                self.reset_term, self.names = func, list(env.event_manager.get_term_cfg(name).params["reset_types"])
            elif hasattr(func, "sampled_tags") and hasattr(func, "names"):  # NIST reset_positioning
                self.reset_term, self.names = func, list(func.names)
        keys = [f"Metrics/success_{p}" for p in self.POOLS] + [f"Metrics/success_student_eval/{n}" for n in self.names]
        self.buffers = {k: deque(maxlen=window) for k in keys}

    def before_step(self) -> None:
        if self.reset_term is not None and not hasattr(self.reset_term, "last_ended_success"):
            self.tags = self.reset_term.sampled_tags.clone()  # NIST: overwritten when done envs reset in step()

    def _outcomes(self, ids: torch.Tensor):
        term = self.env.termination_manager
        if self.reset_term is not None and hasattr(self.reset_term, "last_ended_success"):
            return self.reset_term.last_ended_success[ids].float(), self.reset_term.last_ended_task_id[ids]
        success = term.get_term("success")[ids].float()
        return success, (self.tags[ids] if self.tags is not None else None)

    def after_step(self, dones: torch.Tensor, extras: dict) -> None:
        done = dones.view(-1).bool().to(self.env.device)
        ids = done.nonzero().view(-1)
        if ids.numel():
            success, tags = self._outcomes(ids)
            pools = self.pool_of.to(ids.device)[ids]
            for p, name in enumerate(self.POOLS):
                self.buffers[f"Metrics/success_{name}"].extend(success[pools == p].tolist())
            if tags is not None:
                for t, name in enumerate(self.names):
                    sel = (pools == 0) & (tags == t)
                    self.buffers[f"Metrics/success_student_eval/{name}"].extend(success[sel].tolist())
        stats = torch.tensor([[sum(b), len(b)] for b in self.buffers.values()], dtype=torch.float64)
        if self.distributed:
            stats = stats.to(self.env.device)
            torch.distributed.all_reduce(stats)
        log = extras.setdefault("log", {})
        for (key, _), (total, count) in zip(self.buffers.items(), stats.tolist()):
            if count > 0:
                log[key] = total / count


class DAggerSplitRunner(AtomicOnPolicyRunner, DistillationRunner):
    """``DistillationRunner`` for :class:`DAggerSplit` with per-pool success logging."""

    def __init__(self, env: "VecEnv", train_cfg: dict, log_dir: str | None = None, device: str = "cpu") -> None:
        student_fraction = float(train_cfg.pop("student_fraction", 0.5))
        eval_fraction = float(train_cfg.pop("eval_fraction", 0.1))
        eval_stochastic = bool(train_cfg.pop("eval_stochastic", True))
        n = env.num_envs
        n_eval = round(n * eval_fraction)
        n_student = round((n - n_eval) * student_fraction)
        eval_mask = torch.zeros(n, dtype=torch.bool)
        eval_mask[:n_eval] = True
        student_mask = eval_mask.clone()
        student_mask[n_eval : n_eval + n_student] = True
        super().__init__(env, train_cfg, log_dir=log_dir, device=device)
        self.alg.set_pools(student_mask, eval_mask, eval_stochastic)
        self.alg.episode_hook = _PoolSuccess(env.unwrapped, student_mask, eval_mask, self.is_distributed)
        print(
            f"[DAggerSplitRunner] {n_eval} student-eval / {n_student} student-train /"
            f" {n - n_eval - n_student} teacher-train environments"
            f" (evaluation pool acts with the student {'samples' if eval_stochastic else 'mean'})"
        )

    def load(self, path: str, *args, **kwargs) -> dict:
        infos = OnPolicyRunner.load(self, path, *args, **kwargs)  # RSL-RL returns the checkpoint's ``infos``
        state = (infos or {}).get("env_curriculum") or {}
        keys_list = [("gravity_difficulties", "gravity_frac")]
        # SGS estimates only matter when the reset term samples with SGS (DAgger turns it off).
        with contextlib.suppress(AttributeError, KeyError, ValueError):
            if self.env.unwrapped.event_manager.get_term_cfg("reset_positioning").params.get("sgs", False):
                keys_list.append(("sgs_success_rate",))
        for keys in keys_list:
            part = {k: state[k] for k in keys if k in state}
            if not part:
                continue
            try:
                _restore_curriculum_state(self.env.unwrapped, part)
                print(f"[DAggerSplitRunner] restored {sorted(part)} from {path}")
            except (AttributeError, KeyError, ValueError):
                print(f"[DAggerSplitRunner] environment has no term for {sorted(part)}; not restored")
        return infos
