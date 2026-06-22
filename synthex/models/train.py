"""Train and evaluate the world model (M2).

The honest M2 sanity check is *held-out* error: a faithful synthetic environment
must predict next-state, reward and termination on transitions it never trained
on. ``evaluate_world_model`` reports those numbers; for the observation model it
also reports next-agent-cell accuracy, the most interpretable fidelity measure.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from synthex.envs.gridworld import N_CHANNELS, AGENT_CH
from synthex.models.world_model import (
    ObservationWorldModel,
    LatentWorldModel,
    build_world_model,
)


# --------------------------------------------------------------------- latent regularizers
def _variance_loss(z: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
    std = torch.sqrt(z.var(dim=0) + eps)
    return torch.relu(1.0 - std).mean()


def _covariance_loss(z: torch.Tensor) -> torch.Tensor:
    n, d = z.shape
    zc = z - z.mean(dim=0, keepdim=True)
    cov = (zc.T @ zc) / max(n - 1, 1)
    off_diag = cov - torch.diag(torch.diag(cov))
    return (off_diag.pow(2).sum()) / d


@torch.no_grad()
def _effective_rank(z: torch.Tensor) -> float:
    """exp(entropy of normalized singular values) of the centered embeddings.

    Ranges from 1 (full collapse to a line) up to latent_dim (isotropic). A value
    far below latent_dim means the encoder is using only a few directions, even if
    per-dim variance looks healthy.
    """
    zc = z - z.mean(dim=0, keepdim=True)
    sv = torch.linalg.svdvals(zc)
    sv = sv[sv > 1e-9]
    if sv.numel() == 0:
        return 0.0
    p = sv / sv.sum()
    entropy = -(p * (p + 1e-12).log()).sum()
    return float(torch.exp(entropy))


@torch.no_grad()
def _mean_pairwise_cos(z: torch.Tensor, max_n: int = 1024) -> float:
    """Mean absolute pairwise cosine similarity of embeddings (→1 means collapsed)."""
    if z.shape[0] > max_n:
        z = z[:max_n]
    zn = F.normalize(z, dim=-1)
    g = zn @ zn.T
    n = g.shape[0]
    off = (g.abs().sum() - torch.diagonal(g).abs().sum()) / max(n * (n - 1), 1)
    return float(off)


# --------------------------------------------------------------------- eval
@torch.no_grad()
def evaluate_world_model(model, dataset, grid_size: int | None = None,
                        obs_mode: str = "full") -> dict:
    model.eval()
    obs, act, next_obs = dataset.obs, dataset.action, dataset.next_obs
    reward, done = dataset.reward, dataset.done
    out: dict[str, float] = {}

    if isinstance(model, ObservationWorldModel):
        pred_next, pred_r, done_logit = model(obs, act)
        out["next_obs_mse"] = float(F.mse_loss(pred_next, next_obs))
        out["reward_mae"] = float((pred_r - reward).abs().mean())
        out["done_acc"] = float(((done_logit > 0) == (done > 0.5)).float().mean())
        # next-cell accuracy is only meaningful for full-grid obs (agent channel 0);
        # under egocentric/partial obs the agent is always centred, so skip it.
        if grid_size is not None and obs_mode == "full":
            hw = grid_size * grid_size
            a0, a1 = AGENT_CH * hw, (AGENT_CH + 1) * hw
            pred_cell = pred_next[:, a0:a1].argmax(dim=1)
            true_cell = next_obs[:, a0:a1].argmax(dim=1)
            out["next_cell_acc"] = float((pred_cell == true_cell).float().mean())

    elif isinstance(model, LatentWorldModel):
        res = model(obs, act, next_obs)
        out["latent_pred_mse"] = float(F.mse_loss(res["z_next_pred"], res["z_target"]))
        out["latent_cos"] = float(
            F.cosine_similarity(res["z_next_pred"], res["z_target"], dim=-1).mean()
        )
        out["reward_mae"] = float((res["reward"] - reward).abs().mean())
        out["done_acc"] = float(((res["done_logit"] > 0) == (done > 0.5)).float().mean())
        # Collapse diagnostics. Per-dim std (VICReg target) can sit near 1 while the
        # representation still collapses onto a low-rank subspace, so also report
        # effective rank and mean pairwise cosine across the batch of embeddings.
        z = res["z"]
        out["latent_std"] = float(torch.sqrt(z.var(dim=0) + 1e-4).mean())
        out["latent_eff_rank"] = _effective_rank(z)
        out["latent_mean_cos"] = _mean_pairwise_cos(z)

    model.train()
    return out


# --------------------------------------------------------------------- train
def train_world_model(train_ds, val_ds, cfg, n_actions: int, device,
                      grid_size: int | None = None, obs_mode: str = "full",
                      verbose: bool = True):
    model = build_world_model(train_ds.obs_dim, n_actions, cfg).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    history = []

    # `done` is a rare class (~2% of transitions). Without rebalancing, BCE can
    # collapse to "never terminate", so imagined episodes would never end at the
    # goal — wrecking imagination training. Up-weight the positive class (capped).
    done_mean = float(train_ds.done.mean())
    pos_weight = torch.tensor(min((1.0 - done_mean) / max(done_mean, 1e-4), 20.0),
                              device=device)

    for epoch in range(cfg.epochs):
        model.train()
        ep = {"loss": 0.0, "n": 0}
        for obs, act, next_obs, reward, done in train_ds.batches(cfg.batch_size, seed=epoch):
            opt.zero_grad()

            if isinstance(model, ObservationWorldModel):
                pred_next, pred_r, done_logit = model(obs, act)
                loss_dyn = F.mse_loss(pred_next, next_obs)
                loss_r = F.mse_loss(pred_r, reward)
                loss_d = F.binary_cross_entropy_with_logits(done_logit, done, pos_weight=pos_weight)
                loss = loss_dyn + cfg.reward_loss_weight * loss_r + cfg.done_loss_weight * loss_d
            else:
                res = model(obs, act, next_obs)
                loss_dyn = F.mse_loss(res["z_next_pred"], res["z_target"].detach())
                loss_r = F.mse_loss(res["reward"], reward)
                loss_d = F.binary_cross_entropy_with_logits(res["done_logit"], done, pos_weight=pos_weight)
                loss_v = _variance_loss(res["z"])
                loss_c = _covariance_loss(res["z"])
                loss = (
                    loss_dyn
                    + cfg.reward_loss_weight * loss_r
                    + cfg.done_loss_weight * loss_d
                    + cfg.var_loss_weight * loss_v
                    + cfg.cov_loss_weight * loss_c
                )

            loss.backward()
            opt.step()
            if isinstance(model, LatentWorldModel):
                model.update_target()

            bs = obs.shape[0]
            ep["loss"] += float(loss.detach()) * bs
            ep["n"] += bs

        val = evaluate_world_model(model, val_ds, grid_size=grid_size, obs_mode=obs_mode)
        rec = {"epoch": epoch, "train_loss": ep["loss"] / max(ep["n"], 1), **val}
        history.append(rec)
        if verbose and (epoch % max(cfg.epochs // 10, 1) == 0 or epoch == cfg.epochs - 1):
            metrics = " ".join(f"{k}={v:.4f}" for k, v in val.items())
            print(f"  [wm] epoch {epoch:3d}  loss={rec['train_loss']:.4f}  {metrics}")

    return model, history
