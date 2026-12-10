"""Compact GRU-based SELFIES Variational Autoencoder and evaluation metrics."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem

from molgenesis.artifacts import atomic_torch_save
from molgenesis.chemistry import (
    check_molecule,
    compute_descriptors,
    compute_morgan_fingerprint,
)
from molgenesis.tokenizer import SelfiesTokenizer


class SelfiesVAE(nn.Module):
    """Sequence VAE with GRU encoder/decoder and reparameterized Gaussian latent space."""

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = 96,
        hidden_dim: int = 128,
        latent_dim: int = 32,
        num_layers: int = 1,
        dropout: float = 0.1,
        pad_id: int = 0,
    ) -> None:
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.embedding_dim = int(embedding_dim)
        self.hidden_dim = int(hidden_dim)
        self.latent_dim = int(latent_dim)
        self.num_layers = int(num_layers)
        self.dropout = float(dropout)
        self.pad_id = int(pad_id)

        self.embedding = nn.Embedding(self.vocab_size, self.embedding_dim, padding_idx=self.pad_id)
        gru_drop = self.dropout if self.num_layers > 1 else 0.0
        self.encoder_gru = nn.GRU(
            self.embedding_dim,
            self.hidden_dim,
            num_layers=self.num_layers,
            batch_first=True,
            dropout=gru_drop,
        )
        self.fc_mu = nn.Linear(self.hidden_dim, self.latent_dim)
        self.fc_logvar = nn.Linear(self.hidden_dim, self.latent_dim)

        self.fc_z_to_h = nn.Linear(self.latent_dim, self.hidden_dim * self.num_layers)
        self.decoder_gru = nn.GRU(
            self.embedding_dim + self.latent_dim,
            self.hidden_dim,
            num_layers=self.num_layers,
            batch_first=True,
            dropout=gru_drop,
        )
        self.drop = nn.Dropout(self.dropout)
        self.fc_out = nn.Linear(self.hidden_dim, self.vocab_size)

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        emb = self.drop(self.embedding(x))
        _, h_n = self.encoder_gru(emb)
        h_last = h_n[-1]
        mu = self.fc_mu(h_last)
        logvar = self.fc_logvar(h_last).clamp(min=-10.0, max=10.0)
        return mu, logvar

    @staticmethod
    def reparameterize(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode_teacher_forced(self, x_in: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        bsz, seq_len = x_in.shape
        emb = self.drop(self.embedding(x_in))
        z_rep = z.unsqueeze(1).expand(bsz, seq_len, self.latent_dim)
        dec_in = torch.cat([emb, z_rep], dim=-1)
        h0 = torch.tanh(self.fc_z_to_h(z)).view(bsz, self.num_layers, self.hidden_dim).permute(1, 0, 2).contiguous()
        out, _ = self.decoder_gru(dec_in, h0)
        return self.fc_out(self.drop(out))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        logits = self.decode_teacher_forced(x[:, :-1], z)
        return logits, mu, logvar

    @torch.no_grad()
    def decode_latent(
        self,
        z: torch.Tensor,
        tokenizer: SelfiesTokenizer,
        max_len: int | None = None,
    ) -> list[tuple[str, str | None]]:
        """Autoregressively decode latent vectors z (B, latent_dim) into (selfies, canonical_smiles)."""
        self.eval()
        steps = int(max_len or tokenizer.max_tokens)
        bsz = z.size(0)
        device = z.device
        h = torch.tanh(self.fc_z_to_h(z)).view(bsz, self.num_layers, self.hidden_dim).permute(1, 0, 2).contiguous()
        cur_tok = torch.full((bsz, 1), tokenizer.bos_id, dtype=torch.long, device=device)

        generated = [[] for _ in range(bsz)]
        finished = [False] * bsz

        for _ in range(steps - 1):
            emb = self.embedding(cur_tok)
            dec_in = torch.cat([emb, z.unsqueeze(1)], dim=-1)
            out, h = self.decoder_gru(dec_in, h)
            logits = self.fc_out(out.squeeze(1))
            next_tok = torch.argmax(logits, dim=-1)
            for i in range(bsz):
                if not finished[i]:
                    tid = int(next_tok[i].item())
                    generated[i].append(tid)
                    if tid == tokenizer.eos_id:
                        finished[i] = True
            if all(finished):
                break
            cur_tok = next_tok.unsqueeze(1)

        return [tokenizer.decode_ids(seq) for seq in generated]


def vae_loss_function(
    logits: torch.Tensor,
    targets: torch.Tensor,
    mu: torch.Tensor,
    logvar: torch.Tensor,
    pad_id: int,
    kl_weight: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute masked reconstruction cross-entropy and KL divergence."""
    bsz, seq_len, vocab = logits.shape
    recon_loss = F.cross_entropy(
        logits.reshape(bsz * seq_len, vocab),
        targets.reshape(bsz * seq_len),
        ignore_index=pad_id,
        reduction="mean",
    )
    kl_per_dim = -0.5 * (1.0 + logvar - mu.pow(2) - logvar.exp())
    kl_loss = kl_per_dim.sum(dim=-1).mean()
    total_loss = recon_loss + float(kl_weight) * kl_loss
    return total_loss, recon_loss, kl_loss


def compute_active_latent_dims(mu_batch: torch.Tensor, threshold: float = 0.01) -> int:
    """Count latent dimensions with variance of posterior means above threshold."""
    if mu_batch.size(0) < 2:
        return 0
    variances = torch.var(mu_batch, dim=0, unbiased=False)
    return int((variances > threshold).sum().item())


def train_vae_model(
    smiles_list: list[str],
    cfg: dict[str, Any],
    checkpoint_dir: str | Path,
    device: torch.device,
    cfg_hash: str,
    data_hash: str,
    resume: bool = False,
) -> dict[str, Any]:
    """Train SelfiesVAE on generator training SMILES with KL warmup and checkpointing."""
    logger = logging.getLogger("molgenesis.vae")
    seed = int(cfg["seed"])
    max_tokens = int(cfg["data"]["max_tokens"])
    vae_cfg = cfg["vae"]

    ckpt_dir = Path(checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    last_path = ckpt_dir / "last.pt"
    best_path = ckpt_dir / "best.pt"

    tokenizer, tok_stats = SelfiesTokenizer.fit(smiles_list, max_tokens=max_tokens)
    encoded = [tokenizer.encode(s, pad=True) for s in smiles_list]
    seqs = [seq for seq in encoded if seq is not None]
    if len(seqs) < 4:
        raise RuntimeError(f"Insufficient valid encoded SELFIES sequences ({len(seqs)}) to train VAE.")

    arr = np.asarray(seqs, dtype=np.int64)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(arr))
    n_val = max(1, int(0.1 * len(arr)))
    val_arr = arr[perm[:n_val]]
    tr_arr = arr[perm[n_val:]]
    if len(tr_arr) == 0:
        tr_arr = val_arr

    model = SelfiesVAE(
        vocab_size=tokenizer.vocab_size,
        embedding_dim=int(vae_cfg["embedding_dim"]),
        hidden_dim=int(vae_cfg["hidden_dim"]),
        latent_dim=int(vae_cfg["latent_dim"]),
        num_layers=int(vae_cfg.get("num_layers", 1)),
        dropout=float(vae_cfg.get("dropout", 0.1)),
        pad_id=tokenizer.pad_id,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=float(vae_cfg["learning_rate"]))
    batch_size = int(vae_cfg["batch_size"])
    max_epochs = int(vae_cfg["max_epochs"])
    kl_warmup = max(1, int(vae_cfg.get("kl_warmup_epochs", 10)))
    kl_max_w = float(vae_cfg.get("kl_max_weight", 1.0))
    grad_clip = float(vae_cfg.get("grad_clip", 5.0))
    ckpt_every = int(cfg["runtime"].get("checkpoint_every_epochs", 1))

    start_epoch = 0
    best_val_loss = float("inf")
    history: list[dict[str, Any]] = []

    if resume and last_path.exists():
        ckpt = torch.load(last_path, map_location=device, weights_only=False)
        if ckpt.get("config_hash") != cfg_hash or ckpt.get("data_hash") != data_hash:
            raise RuntimeError("Cannot resume VAE checkpoint: config_hash or data_hash mismatch.")
        tokenizer = SelfiesTokenizer.from_dict(ckpt["tokenizer"])
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_val_loss = float(ckpt["best_val_loss"])
        history = list(ckpt.get("history", []))
        logger.info("Resumed VAE training from epoch %d", start_epoch)

    for epoch in range(start_epoch, max_epochs):
        kl_w = kl_max_w * min(1.0, (epoch + 1) / kl_warmup)
        model.train()
        tr_perm = rng.permutation(len(tr_arr))
        tr_total, tr_recon, tr_kl, n_batches = 0.0, 0.0, 0.0, 0

        for start in range(0, len(tr_perm), batch_size):
            xb = torch.tensor(tr_arr[tr_perm[start : start + batch_size]], dtype=torch.long, device=device)
            optimizer.zero_grad(set_to_none=True)
            logits, mu, logvar = model(xb)
            loss, recon, kl = vae_loss_function(
                logits, xb[:, 1:], mu, logvar, pad_id=tokenizer.pad_id, kl_weight=kl_w
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            tr_total += float(loss.item())
            tr_recon += float(recon.item())
            tr_kl += float(kl.item())
            n_batches += 1

        # Validation pass
        model.eval()
        val_losses = []
        val_mus = []
        with torch.no_grad():
            for start in range(0, len(val_arr), batch_size):
                xb = torch.tensor(val_arr[start : start + batch_size], dtype=torch.long, device=device)
                logits, mu, logvar = model(xb)
                v_loss, _, _ = vae_loss_function(
                    logits, xb[:, 1:], mu, logvar, pad_id=tokenizer.pad_id, kl_weight=kl_w
                )
                val_losses.append(float(v_loss.item()))
                val_mus.append(mu.cpu())

        val_loss = float(np.mean(val_losses))
        active_dims = compute_active_latent_dims(torch.cat(val_mus, dim=0))
        epoch_stat = {
            "epoch": epoch,
            "kl_weight": kl_w,
            "train_loss": tr_total / max(1, n_batches),
            "train_recon": tr_recon / max(1, n_batches),
            "train_kl": tr_kl / max(1, n_batches),
            "val_loss": val_loss,
            "active_latent_dims": active_dims,
        }
        history.append(epoch_stat)

        improved = val_loss < best_val_loss
        if improved:
            best_val_loss = val_loss

        state = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "arch": {
                "vocab_size": tokenizer.vocab_size,
                "embedding_dim": model.embedding_dim,
                "hidden_dim": model.hidden_dim,
                "latent_dim": model.latent_dim,
                "num_layers": model.num_layers,
                "dropout": model.dropout,
                "pad_id": tokenizer.pad_id,
            },
            "tokenizer": tokenizer.to_dict(),
            "tokenizer_stats": tok_stats,
            "best_val_loss": best_val_loss,
            "history": history,
            "config_hash": cfg_hash,
            "data_hash": data_hash,
        }
        if improved or not best_path.exists():
            atomic_torch_save(state, best_path)
        if (epoch + 1) % ckpt_every == 0 or (epoch + 1) == max_epochs:
            atomic_torch_save(state, last_path)

    return {
        "best_path": str(best_path),
        "last_path": str(last_path),
        "tokenizer_stats": tok_stats,
        "vocab_size": tokenizer.vocab_size,
        "history": history,
    }


def load_vae_model(checkpoint_path: str | Path, device: torch.device) -> tuple[SelfiesVAE, SelfiesTokenizer, dict[str, Any]]:
    """Load a saved SelfiesVAE and its SelfiesTokenizer."""
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    arch = ckpt["arch"]
    model = SelfiesVAE(
        vocab_size=int(arch["vocab_size"]),
        embedding_dim=int(arch["embedding_dim"]),
        hidden_dim=int(arch["hidden_dim"]),
        latent_dim=int(arch["latent_dim"]),
        num_layers=int(arch["num_layers"]),
        dropout=float(arch["dropout"]),
        pad_id=int(arch["pad_id"]),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    tokenizer = SelfiesTokenizer.from_dict(ckpt["tokenizer"])
    return model, tokenizer, ckpt


def evaluate_vae_generation(
    model: SelfiesVAE,
    tokenizer: SelfiesTokenizer,
    train_smiles: list[str],
    cfg: dict[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    """Evaluate unconditional generation and compare against random training-set resampling."""
    n_samples = int(cfg["vae"].get("eval_samples", 128))
    chem_cfg = cfg["chemistry"]
    train_set = set(train_smiles)
    seed = int(cfg["seed"])

    torch.manual_seed(seed)
    z = torch.randn((n_samples, model.latent_dim), device=device)
    decoded = model.decode_latent(z, tokenizer)

    def _summarize_smiles(candidates: list[str | None]) -> dict[str, Any]:
        valid_smiles: list[str] = []
        accepted_smiles: list[str] = []
        scaffolds: set[str] = set()
        for smi in candidates:
            if smi is None:
                continue
            valid_smiles.append(smi)
            chk = check_molecule(smi, chem_cfg)
            if chk.accepted and chk.canonical_smiles and chk.scaffold_id:
                accepted_smiles.append(chk.canonical_smiles)
                scaffolds.add(chk.scaffold_id)

        unique_valid = list(dict.fromkeys(valid_smiles))
        unique_accepted = list(dict.fromkeys(accepted_smiles))
        novel = [s for s in unique_accepted if s not in train_set]

        # Internal fingerprint diversity on up to 200 unique accepted molecules
        fps = []
        mws = []
        clogps = []
        for s in unique_accepted[:200]:
            mol = Chem.MolFromSmiles(s)
            if mol is not None:
                fps.append(compute_morgan_fingerprint(mol, radius=2, nbits=1024))
                d = compute_descriptors(mol)
                mws.append(d["mol_weight"])
                clogps.append(d["clogp"])

        int_div = None
        if len(fps) >= 2:
            mat = np.stack(fps, axis=0) > 0
            sims = []
            for i in range(len(mat)):
                inter = np.logical_and(mat[i + 1 :], mat[i]).sum(axis=1).astype(np.float64)
                union = np.logical_or(mat[i + 1 :], mat[i]).sum(axis=1).astype(np.float64)
                pair_sim = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
                sims.extend(pair_sim.tolist())
            int_div = float(1.0 - np.mean(sims)) if sims else None

        return {
            "n_samples": n_samples,
            "valid_count": len(valid_smiles),
            "valid_rate": len(valid_smiles) / max(1, n_samples),
            "domain_accepted_count": len(accepted_smiles),
            "domain_accepted_rate": len(accepted_smiles) / max(1, n_samples),
            "unique_valid_count": len(unique_valid),
            "unique_accepted_count": len(unique_accepted),
            "novel_accepted_count": len(novel),
            "novel_rate_among_accepted": len(novel) / max(1, len(unique_accepted)) if unique_accepted else 0.0,
            "unique_scaffolds": len(scaffolds),
            "internal_diversity": int_div,
            "mean_mw": float(np.mean(mws)) if mws else None,
            "mean_clogp": float(np.mean(clogps)) if clogps else None,
            "sample_smiles": unique_accepted[:20],
        }

    vae_metrics = _summarize_smiles([smi for _, smi in decoded])

    # Sanity baseline: random resampling from generator training set
    rng = np.random.default_rng(seed)
    resamp_idx = rng.choice(len(train_smiles), size=min(n_samples, len(train_smiles)), replace=True)
    resamp_smiles = [train_smiles[int(i)] for i in resamp_idx]
    baseline_metrics = _summarize_smiles(resamp_smiles)

    return {
        "vae_generation": vae_metrics,
        "random_train_resampling": baseline_metrics,
    }
