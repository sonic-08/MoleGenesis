"""Compact edge-conditioned message-passing neural network in plain PyTorch."""

from __future__ import annotations

import logging
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from molgenesis.artifacts import atomic_torch_save
from molgenesis.baseline import compute_regression_metrics
from molgenesis.graph import ATOM_FEAT_DIM, BOND_FEAT_DIM, BatchedGraph, MolGraph, collate_mol_graphs


class TargetScaler:
    """Standardizes scalar regression targets on training data only."""

    def __init__(self, mean: float = 0.0, std: float = 1.0) -> None:
        self.mean = float(mean)
        self.std = float(std) if float(std) > 1e-8 else 1.0

    @classmethod
    def fit(cls, targets: np.ndarray) -> "TargetScaler":
        arr = np.asarray(targets, dtype=np.float64)
        return cls(mean=float(np.mean(arr)), std=float(np.std(arr)))

    def transform(self, targets: np.ndarray | torch.Tensor) -> Any:
        return (targets - self.mean) / self.std

    def inverse_transform(self, scaled: np.ndarray | torch.Tensor) -> Any:
        return scaled * self.std + self.mean

    def state_dict(self) -> dict[str, float]:
        return {"mean": self.mean, "std": self.std}

    @classmethod
    def from_state_dict(cls, state: dict[str, float]) -> "TargetScaler":
        return cls(mean=state["mean"], std=state["std"])


class EdgeConditionedMPNNLayer(nn.Module):
    """Message-passing layer with edge-conditioned messages and residual update."""

    def __init__(self, hidden_dim: int, edge_dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.msg_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2 + edge_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.update_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        h: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
    ) -> torch.Tensor:
        agg = torch.zeros_like(h)
        if edge_index.numel() > 0:
            src, dst = edge_index[0], edge_index[1]
            msg_in = torch.cat([h[src], h[dst], edge_attr], dim=-1)
            msg = self.msg_mlp(msg_in)
            agg.index_add_(0, dst, msg)

        upd = self.update_mlp(torch.cat([h, agg], dim=-1))
        return self.norm(h + upd)


class CompactGNN(nn.Module):
    """Compact MPNN for molecular property prediction."""

    def __init__(
        self,
        atom_dim: int = ATOM_FEAT_DIM,
        edge_dim: int = BOND_FEAT_DIM,
        hidden_dim: int = 96,
        message_steps: int = 3,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.atom_dim = atom_dim
        self.edge_dim = edge_dim
        self.hidden_dim = hidden_dim
        self.message_steps = message_steps
        self.dropout = dropout

        self.atom_proj = nn.Sequential(
            nn.Linear(atom_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.layers = nn.ModuleList(
            [
                EdgeConditionedMPNNLayer(hidden_dim, edge_dim, dropout=dropout)
                for _ in range(message_steps)
            ]
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, max(16, hidden_dim // 2)),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(max(16, hidden_dim // 2), 1),
        )

    def forward(self, batch_graph: BatchedGraph) -> torch.Tensor:
        h = self.atom_proj(batch_graph.x)
        for layer in self.layers:
            h = layer(h, batch_graph.edge_index, batch_graph.edge_attr)

        # Graph mean pooling using index_add_
        pooled = torch.zeros(
            (batch_graph.num_graphs, h.size(-1)), dtype=h.dtype, device=h.device
        )
        pooled.index_add_(0, batch_graph.batch, h)
        counts = torch.zeros(
            (batch_graph.num_graphs, 1), dtype=h.dtype, device=h.device
        )
        ones = torch.ones((h.size(0), 1), dtype=h.dtype, device=h.device)
        counts.index_add_(0, batch_graph.batch, ones)
        pooled = pooled / counts.clamp(min=1.0)
        return self.head(pooled)


def _iter_batches(
    graphs: list[MolGraph],
    targets: np.ndarray | None,
    batch_size: int,
    shuffle: bool,
    rng: np.random.Generator | None = None,
) -> list[BatchedGraph]:
    indices = np.arange(len(graphs))
    if shuffle:
        if rng is not None:
            rng.shuffle(indices)
        else:
            np.random.shuffle(indices)

    batches: list[BatchedGraph] = []
    for start in range(0, len(indices), batch_size):
        sel = indices[start : start + batch_size]
        sub_g = [graphs[int(i)] for i in sel]
        sub_y = [float(targets[int(i)]) for i in sel] if targets is not None else None
        batches.append(collate_mol_graphs(sub_g, sub_y))
    return batches


@torch.no_grad()
def predict_gnn_model(
    model: CompactGNN,
    scaler: TargetScaler,
    graphs: list[MolGraph],
    device: torch.device,
    batch_size: int = 64,
) -> np.ndarray:
    """Predict in physical units using a single trained CompactGNN."""
    model.eval()
    preds: list[np.ndarray] = []
    for bg in _iter_batches(graphs, None, batch_size=batch_size, shuffle=False):
        out = model(bg.to(device)).squeeze(-1).detach().cpu().numpy()
        preds.append(scaler.inverse_transform(out))
    if not preds:
        return np.array([], dtype=np.float64)
    return np.concatenate(preds, axis=0)


def _capture_rng_states() -> dict[str, Any]:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def _restore_rng_states(states: dict[str, Any]) -> None:
    if "python" in states:
        random.setstate(states["python"])
    if "numpy" in states:
        np.random.set_state(states["numpy"])
    if "torch" in states:
        torch.set_rng_state(states["torch"])
    if states.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(states["cuda"])


def train_gnn_member(
    train_graphs: list[MolGraph],
    train_targets: np.ndarray,
    val_graphs: list[MolGraph],
    val_targets: np.ndarray,
    cfg: dict[str, Any],
    member_seed: int,
    checkpoint_dir: str | Path,
    device: torch.device,
    cfg_hash: str,
    split_hash: str,
    resume: bool = False,
) -> dict[str, Any]:
    """Train one CompactGNN ensemble member with atomic checkpointing and resume."""
    logger = logging.getLogger("molgenesis.gnn")
    gnn_cfg = cfg["gnn"]
    ckpt_dir = Path(checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    last_path = ckpt_dir / "last.pt"
    best_path = ckpt_dir / "best.pt"

    hidden_dim = int(gnn_cfg["hidden_dim"])
    message_steps = int(gnn_cfg["message_steps"])
    dropout = float(gnn_cfg.get("dropout", 0.1))
    batch_size = int(gnn_cfg["batch_size"])
    max_epochs = int(gnn_cfg["max_epochs"])
    patience = int(gnn_cfg["patience"])
    lr = float(gnn_cfg["learning_rate"])
    weight_decay = float(gnn_cfg.get("weight_decay", 1e-4))
    grad_clip = float(gnn_cfg.get("grad_clip", 5.0))
    loss_name = str(gnn_cfg.get("loss", "huber")).lower()
    ckpt_every = int(cfg["runtime"].get("checkpoint_every_epochs", 1))

    scaler = TargetScaler.fit(train_targets)
    y_tr_scaled = scaler.transform(train_targets)

    model = CompactGNN(
        atom_dim=ATOM_FEAT_DIM,
        edge_dim=BOND_FEAT_DIM,
        hidden_dim=hidden_dim,
        message_steps=message_steps,
        dropout=dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=max(2, patience // 3)
    )
    criterion = nn.HuberLoss(delta=1.0) if loss_name == "huber" else nn.MSELoss()

    start_epoch = 0
    best_val_rmse = float("inf")
    epochs_no_improve = 0
    history: list[dict[str, float]] = []

    if resume and last_path.exists():
        ckpt = torch.load(last_path, map_location=device, weights_only=False)
        if ckpt.get("config_hash") != cfg_hash or ckpt.get("split_hash") != split_hash:
            raise RuntimeError(
                f"Cannot resume GNN checkpoint {last_path}: config_hash or split_hash mismatch."
            )
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        scaler = TargetScaler.from_state_dict(ckpt["scaler"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_val_rmse = float(ckpt["best_val_rmse"])
        epochs_no_improve = int(ckpt["epochs_no_improve"])
        history = list(ckpt.get("history", []))
        if "rng_states" in ckpt:
            _restore_rng_states(ckpt["rng_states"])
        logger.info("Resumed GNN member seed=%d from epoch %d", member_seed, start_epoch)

    rng = np.random.default_rng(member_seed + start_epoch)
    use_val = len(val_graphs) > 0

    for epoch in range(start_epoch, max_epochs):
        model.train()
        total_loss = 0.0
        total_count = 0
        for bg in _iter_batches(train_graphs, y_tr_scaled, batch_size=batch_size, shuffle=True, rng=rng):
            bg_dev = bg.to(device)
            optimizer.zero_grad(set_to_none=True)
            pred = model(bg_dev)
            assert bg_dev.targets is not None
            loss = criterion(pred, bg_dev.targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            total_loss += float(loss.item()) * bg_dev.num_graphs
            total_count += bg_dev.num_graphs

        train_loss = total_loss / max(1, total_count)

        if use_val:
            val_preds = predict_gnn_model(model, scaler, val_graphs, device=device, batch_size=batch_size)
            val_rmse = float(np.sqrt(np.mean((val_targets - val_preds) ** 2)))
        else:
            tr_preds = predict_gnn_model(model, scaler, train_graphs, device=device, batch_size=batch_size)
            val_rmse = float(np.sqrt(np.mean((train_targets - tr_preds) ** 2)))

        scheduler.step(val_rmse)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_rmse": val_rmse})

        improved = val_rmse < best_val_rmse - 1e-6
        if improved:
            best_val_rmse = val_rmse
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        state = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "arch": {
                "atom_dim": ATOM_FEAT_DIM,
                "edge_dim": BOND_FEAT_DIM,
                "hidden_dim": hidden_dim,
                "message_steps": message_steps,
                "dropout": dropout,
            },
            "best_val_rmse": best_val_rmse,
            "epochs_no_improve": epochs_no_improve,
            "history": history,
            "rng_states": _capture_rng_states(),
            "config_hash": cfg_hash,
            "split_hash": split_hash,
            "member_seed": member_seed,
        }

        if improved or not best_path.exists():
            atomic_torch_save(state, best_path)
        if (epoch + 1) % ckpt_every == 0 or (epoch + 1) == max_epochs:
            atomic_torch_save(state, last_path)

        if epochs_no_improve >= patience:
            logger.info("Early stopping GNN member seed=%d at epoch %d", member_seed, epoch)
            break

    # Load best weights for final return
    best_ckpt = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt["model_state_dict"])
    return {
        "model": model,
        "scaler": scaler,
        "best_path": str(best_path),
        "last_path": str(last_path),
        "best_val_rmse": float(best_ckpt["best_val_rmse"]),
        "history": best_ckpt["history"],
    }


def load_gnn_member(checkpoint_path: str | Path, device: torch.device) -> tuple[CompactGNN, TargetScaler, dict[str, Any]]:
    """Load a saved CompactGNN checkpoint."""
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    arch = ckpt["arch"]
    model = CompactGNN(
        atom_dim=int(arch["atom_dim"]),
        edge_dim=int(arch["edge_dim"]),
        hidden_dim=int(arch["hidden_dim"]),
        message_steps=int(arch["message_steps"]),
        dropout=float(arch["dropout"]),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    scaler = TargetScaler.from_state_dict(ckpt["scaler"])
    return model, scaler, ckpt


def predict_gnn_ensemble(
    checkpoint_paths: list[str | Path],
    graphs: list[MolGraph],
    device: torch.device,
    batch_size: int = 64,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ensemble mean and std predictions in physical units."""
    all_preds: list[np.ndarray] = []
    for path in checkpoint_paths:
        model, scaler, _ = load_gnn_member(path, device=device)
        preds = predict_gnn_model(model, scaler, graphs, device=device, batch_size=batch_size)
        all_preds.append(preds)
    stacked = np.stack(all_preds, axis=0)
    mean = np.mean(stacked, axis=0)
    std = np.std(stacked, axis=0, ddof=0) if stacked.shape[0] > 1 else np.zeros_like(mean)
    return mean, std
