"""Phase 4: Generator diagnostics, KL-free-bits + word-dropout VAE, AR baseline, and diversity benchmarks."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem

from molgenesis.artifacts import atomic_torch_save, atomic_write_json
from molgenesis.chemistry import (
    check_molecule,
    compute_descriptors,
    compute_morgan_fingerprint,
    max_tanimoto_similarity,
)
from molgenesis.tokenizer import SelfiesTokenizer
from molgenesis.vae import SelfiesVAE, compute_active_latent_dims, load_vae_model


@torch.no_grad()
def decode_vae_with_temperature(
    vae: SelfiesVAE,
    z: torch.Tensor,
    tokenizer: SelfiesTokenizer,
    temperature: float = 1.0,
    top_p: float = 0.95,
    max_len: int | None = None,
) -> list[tuple[str, str | None]]:
    """Decode latent vectors with greedy (T<=0) or nucleus-filtered stochastic sampling."""
    if temperature <= 0.0:
        return vae.decode_latent(z, tokenizer, max_len=max_len)

    vae.eval()
    steps = int(max_len or tokenizer.max_tokens)
    bsz = z.size(0)
    device = z.device
    h = torch.tanh(vae.fc_z_to_h(z)).view(bsz, vae.num_layers, vae.hidden_dim).permute(1, 0, 2).contiguous()
    cur_tok = torch.full((bsz, 1), tokenizer.bos_id, dtype=torch.long, device=device)

    generated: list[list[int]] = [[] for _ in range(bsz)]
    finished = [False] * bsz

    for _ in range(steps - 1):
        emb = vae.embedding(cur_tok)
        dec_in = torch.cat([emb, z.unsqueeze(1)], dim=-1)
        out, h = vae.decoder_gru(dec_in, h)
        logits = vae.fc_out(out.squeeze(1)) / float(temperature)
        # Prevent sampling PAD or BOS
        logits[:, tokenizer.pad_id] = -1e9
        logits[:, tokenizer.bos_id] = -1e9

        probs = F.softmax(logits, dim=-1)
        if 0.0 < top_p < 1.0:
            sorted_probs, sorted_idx = torch.sort(probs, descending=True, dim=-1)
            cum_probs = torch.cumsum(sorted_probs, dim=-1)
            remove_mask = cum_probs - sorted_probs > top_p
            sorted_probs = sorted_probs.masked_fill(remove_mask, 0.0)
            sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True).clamp(min=1e-9)
            sampled_rel = torch.multinomial(sorted_probs, num_samples=1)
            next_tok = torch.gather(sorted_idx, 1, sampled_rel).squeeze(1)
        else:
            next_tok = torch.multinomial(probs, num_samples=1).squeeze(1)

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


class SelfiesAutoregressiveLM(nn.Module):
    """Lightweight GRU language model over SELFIES tokens as a non-latent benchmark baseline."""

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = 64,
        hidden_dim: int = 128,
        num_layers: int = 1,
        dropout: float = 0.1,
        pad_id: int = 0,
    ) -> None:
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.embedding_dim = int(embedding_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_layers = int(num_layers)
        self.dropout = float(dropout)
        self.pad_id = int(pad_id)

        self.embedding = nn.Embedding(self.vocab_size, self.embedding_dim, padding_idx=self.pad_id)
        self.gru = nn.GRU(
            self.embedding_dim,
            self.hidden_dim,
            num_layers=self.num_layers,
            batch_first=True,
            dropout=self.dropout if self.num_layers > 1 else 0.0,
        )
        self.drop = nn.Dropout(self.dropout)
        self.fc_out = nn.Linear(self.hidden_dim, self.vocab_size)

    def forward(self, x_in: torch.Tensor) -> torch.Tensor:
        emb = self.drop(self.embedding(x_in))
        out, _ = self.gru(emb)
        return self.fc_out(self.drop(out))

    @torch.no_grad()
    def sample(
        self,
        n_samples: int,
        tokenizer: SelfiesTokenizer,
        device: torch.device,
        temperature: float = 1.0,
    ) -> list[tuple[str, str | None]]:
        self.eval()
        cur_tok = torch.full((n_samples, 1), tokenizer.bos_id, dtype=torch.long, device=device)
        h: torch.Tensor | None = None
        generated: list[list[int]] = [[] for _ in range(n_samples)]
        finished = [False] * n_samples
        for _ in range(tokenizer.max_tokens - 1):
            emb = self.embedding(cur_tok)
            out, h = self.gru(emb, h)
            logits = self.fc_out(out.squeeze(1)) / max(0.1, float(temperature))
            logits[:, tokenizer.pad_id] = -1e9
            logits[:, tokenizer.bos_id] = -1e9
            probs = F.softmax(logits, dim=-1)
            next_tok = torch.multinomial(probs, num_samples=1).squeeze(1)
            for i in range(n_samples):
                if not finished[i]:
                    tid = int(next_tok[i].item())
                    generated[i].append(tid)
                    if tid == tokenizer.eos_id:
                        finished[i] = True
            if all(finished):
                break
            cur_tok = next_tok.unsqueeze(1)
        return [tokenizer.decode_ids(seq) for seq in generated]


def _apply_word_dropout(x_in: torch.Tensor, unk_id: int, pad_id: int, bos_id: int, p: float) -> torch.Tensor:
    if p <= 0.0:
        return x_in
    mask = (torch.rand_like(x_in, dtype=torch.float32) < p) & (x_in != pad_id) & (x_in != bos_id)
    out = x_in.clone()
    out[mask] = unk_id
    return out


def train_phase2_vae(
    smiles_list: list[str],
    cfg: dict[str, Any],
    ckpt_dir: str | Path,
    device: torch.device,
    cfg_hash: str,
    data_hash: str,
) -> dict[str, Any]:
    """Train Phase 2 SELFIES VAE with KL free-bits and decoder word-dropout to prevent mode collapse."""
    seed = int(cfg["seed"])
    max_tokens = int(cfg["data"]["max_tokens"])
    g_cfg = cfg["phase2"]["generator"]
    vae_cfg = cfg["vae"]

    ckpt_path = Path(ckpt_dir)
    ckpt_path.mkdir(parents=True, exist_ok=True)
    best_path = ckpt_path / "best_phase2_vae.pt"

    tokenizer, tok_stats = SelfiesTokenizer.fit(smiles_list, max_tokens=max_tokens)
    encoded = [tokenizer.encode(s, pad=True) for s in smiles_list]
    seqs = [seq for seq in encoded if seq is not None]
    arr = np.asarray(seqs, dtype=np.int64)

    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(arr))
    n_val = max(1, int(0.1 * len(arr)))
    val_arr = arr[perm[:n_val]]
    tr_arr = arr[perm[n_val:]] if len(arr) > n_val else val_arr

    model = SelfiesVAE(
        vocab_size=tokenizer.vocab_size,
        embedding_dim=int(vae_cfg["embedding_dim"]),
        hidden_dim=int(g_cfg.get("hidden_dim", vae_cfg["hidden_dim"])),
        latent_dim=int(g_cfg.get("latent_dim", vae_cfg["latent_dim"])),
        num_layers=int(vae_cfg.get("num_layers", 1)),
        dropout=float(vae_cfg.get("dropout", 0.15)),
        pad_id=tokenizer.pad_id,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=float(vae_cfg["learning_rate"]))
    batch_size = int(vae_cfg["batch_size"])
    max_epochs = int(g_cfg.get("max_epochs", vae_cfg["max_epochs"]))
    kl_warmup = max(1, int(vae_cfg.get("kl_warmup_epochs", 10)))
    kl_max_w = float(g_cfg.get("kl_max_weight", 0.15))
    free_bits = float(g_cfg.get("kl_free_bits", 0.05))
    word_drop = float(g_cfg.get("word_dropout", 0.15))

    best_val_recon = float("inf")
    history: list[dict[str, Any]] = []

    for epoch in range(max_epochs):
        kl_w = kl_max_w * min(1.0, (epoch + 1) / kl_warmup)
        model.train()
        tr_perm = rng.permutation(len(tr_arr))
        tr_recon_sum, tr_kl_sum, nb = 0.0, 0.0, 0

        for start in range(0, len(tr_perm), batch_size):
            xb = torch.tensor(tr_arr[tr_perm[start : start + batch_size]], dtype=torch.long, device=device)
            optimizer.zero_grad(set_to_none=True)
            mu, logvar = model.encode(xb)
            z = model.reparameterize(mu, logvar)
            x_in_drop = _apply_word_dropout(xb[:, :-1], tokenizer.unk_id, tokenizer.pad_id, tokenizer.bos_id, word_drop)
            logits = model.decode_teacher_forced(x_in_drop, z)

            bsz, seq_len, vocab = logits.shape
            recon = F.cross_entropy(
                logits.reshape(bsz * seq_len, vocab),
                xb[:, 1:].reshape(bsz * seq_len),
                ignore_index=tokenizer.pad_id,
                reduction="mean",
            )
            kl_per_dim = -0.5 * (1.0 + logvar - mu.pow(2) - logvar.exp())
            kl_free = torch.clamp(kl_per_dim, min=free_bits).sum(dim=-1).mean()
            kl_raw = kl_per_dim.sum(dim=-1).mean()
            loss = recon + kl_w * kl_free
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()

            tr_recon_sum += float(recon.item())
            tr_kl_sum += float(kl_raw.item())
            nb += 1

        model.eval()
        val_recons, val_mus = [], []
        token_correct, token_total = 0, 0
        with torch.no_grad():
            for start in range(0, len(val_arr), batch_size):
                xb = torch.tensor(val_arr[start : start + batch_size], dtype=torch.long, device=device)
                logits, mu, _ = model(xb)
                targets = xb[:, 1:]
                bsz, seq_len, vocab = logits.shape
                r = F.cross_entropy(
                    logits.reshape(bsz * seq_len, vocab),
                    targets.reshape(bsz * seq_len),
                    ignore_index=tokenizer.pad_id,
                    reduction="mean",
                )
                val_recons.append(float(r.item()))
                val_mus.append(mu.cpu())
                preds = torch.argmax(logits, dim=-1)
                mask = targets != tokenizer.pad_id
                token_correct += int(((preds == targets) & mask).sum().item())
                token_total += int(mask.sum().item())

        val_recon = float(np.mean(val_recons))
        active_dims = compute_active_latent_dims(torch.cat(val_mus, dim=0))
        tok_acc = token_correct / max(1, token_total)
        history.append(
            {
                "epoch": epoch,
                "kl_weight": kl_w,
                "train_recon": tr_recon_sum / max(1, nb),
                "train_kl_raw": tr_kl_sum / max(1, nb),
                "val_recon": val_recon,
                "val_token_acc": tok_acc,
                "active_latent_dims": active_dims,
            }
        )
        if val_recon < best_val_recon or not best_path.exists():
            best_val_recon = val_recon
            atomic_torch_save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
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
                    "history": history,
                    "config_hash": cfg_hash,
                    "data_hash": data_hash,
                },
                best_path,
            )

    return {"best_path": str(best_path), "history": history, "tokenizer_stats": tok_stats}


def train_autoregressive_baseline(
    smiles_list: list[str],
    cfg: dict[str, Any],
    ckpt_dir: str | Path,
    device: torch.device,
) -> Path:
    """Train lightweight SELFIES autoregressive LM baseline on the same corpus."""
    seed = int(cfg["seed"])
    max_tokens = int(cfg["data"]["max_tokens"])
    g_cfg = cfg["phase2"]["generator"]
    vae_cfg = cfg["vae"]

    ckpt_path = Path(ckpt_dir)
    ckpt_path.mkdir(parents=True, exist_ok=True)
    best_path = ckpt_path / "best_ar_lm.pt"

    tokenizer, _ = SelfiesTokenizer.fit(smiles_list, max_tokens=max_tokens)
    seqs = [seq for s in smiles_list if (seq := tokenizer.encode(s, pad=True)) is not None]
    arr = np.asarray(seqs, dtype=np.int64)
    rng = np.random.default_rng(seed)

    model = SelfiesAutoregressiveLM(
        vocab_size=tokenizer.vocab_size,
        embedding_dim=int(vae_cfg["embedding_dim"]),
        hidden_dim=int(g_cfg.get("hidden_dim", vae_cfg["hidden_dim"])),
        num_layers=1,
        dropout=float(vae_cfg.get("dropout", 0.1)),
        pad_id=tokenizer.pad_id,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=float(vae_cfg["learning_rate"]))
    batch_size = int(vae_cfg["batch_size"])
    max_epochs = int(g_cfg.get("max_epochs", vae_cfg["max_epochs"]))

    for _ in range(max_epochs):
        model.train()
        perm = rng.permutation(len(arr))
        for start in range(0, len(perm), batch_size):
            xb = torch.tensor(arr[perm[start : start + batch_size]], dtype=torch.long, device=device)
            opt.zero_grad(set_to_none=True)
            logits = model(xb[:, :-1])
            bsz, sl, voc = logits.shape
            loss = F.cross_entropy(logits.reshape(bsz * sl, voc), xb[:, 1:].reshape(bsz * sl), ignore_index=tokenizer.pad_id)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()

    atomic_torch_save(
        {
            "model_state_dict": model.state_dict(),
            "arch": {
                "vocab_size": tokenizer.vocab_size,
                "embedding_dim": model.embedding_dim,
                "hidden_dim": model.hidden_dim,
                "num_layers": model.num_layers,
                "dropout": model.dropout,
                "pad_id": tokenizer.pad_id,
            },
            "tokenizer": tokenizer.to_dict(),
        },
        best_path,
    )
    return best_path


def load_ar_lm(checkpoint_path: str | Path, device: torch.device) -> tuple[SelfiesAutoregressiveLM, SelfiesTokenizer]:
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    arch = ckpt["arch"]
    mdl = SelfiesAutoregressiveLM(**arch).to(device)
    mdl.load_state_dict(ckpt["model_state_dict"])
    mdl.eval()
    return mdl, SelfiesTokenizer.from_dict(ckpt["tokenizer"])


def summarize_generated_candidates(
    candidates: list[str | None],
    train_smiles: list[str],
    labeled_train_smiles: list[str],
    chem_cfg: dict[str, Any],
    elapsed_sec: float,
    method_label: str,
    seed: int,
) -> dict[str, Any]:
    """Compute exact-denominator generation metrics, scaffold diversity, internal diversity, and in-domain rate."""
    n_samples = len(candidates)
    gen_train_set = set(train_smiles)
    ood_thresh = float(chem_cfg.get("ood_similarity_threshold", 0.30))

    ref_fps = []
    for s in labeled_train_smiles[:2000]:
        m = Chem.MolFromSmiles(s)
        if m is not None:
            ref_fps.append(compute_morgan_fingerprint(m, radius=2, nbits=1024))
    ref_mat = np.stack(ref_fps, axis=0) if ref_fps else np.zeros((0, 1024), dtype=np.float32)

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
    novel = [s for s in unique_accepted if s not in gen_train_set]

    fps, mws = [], []
    in_domain_cnt = 0
    for s in unique_accepted[:300]:
        mol = Chem.MolFromSmiles(s)
        if mol is not None:
            fp = compute_morgan_fingerprint(mol, radius=2, nbits=1024)
            fps.append(fp)
            mws.append(compute_descriptors(mol)["mol_weight"])
            if max_tanimoto_similarity(fp, ref_mat) >= ood_thresh:
                in_domain_cnt += 1

    int_div = None
    if len(fps) >= 2:
        mat = np.stack(fps, axis=0) > 0
        sims = []
        for i in range(len(mat)):
            inter = np.logical_and(mat[i + 1 :], mat[i]).sum(axis=1).astype(np.float64)
            union = np.logical_or(mat[i + 1 :], mat[i]).sum(axis=1).astype(np.float64)
            pair = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
            sims.extend(pair.tolist())
        int_div = float(1.0 - np.mean(sims)) if sims else None

    return {
        "method": method_label,
        "seed": seed,
        "n_samples": n_samples,
        "valid_count": len(valid_smiles),
        "valid_rate": len(valid_smiles) / max(1, n_samples),
        "domain_accepted_count": len(accepted_smiles),
        "domain_accepted_rate": len(accepted_smiles) / max(1, n_samples),
        "unique_valid_count": len(unique_valid),
        "unique_accepted_count": len(unique_accepted),
        "unique_fraction_of_samples": len(unique_accepted) / max(1, n_samples),
        "unique_fraction_of_valid": len(unique_valid) / max(1, len(valid_smiles)) if valid_smiles else 0.0,
        "novel_accepted_count": len(novel),
        "novel_rate_among_accepted": len(novel) / max(1, len(unique_accepted)) if unique_accepted else 0.0,
        "unique_scaffolds": len(scaffolds),
        "internal_diversity": int_div,
        "in_domain_rate_among_sampled_accepted": in_domain_cnt / max(1, min(len(unique_accepted), 300)) if unique_accepted else 0.0,
        "mean_mw": float(np.mean(mws)) if mws else None,
        "latency_sec": round(elapsed_sec, 3),
    }


def diagnose_and_benchmark_generators(
    vae_ckpt: Path,
    ar_ckpt: Path | None,
    train_smiles: list[str],
    labeled_train_smiles: list[str],
    cfg: dict[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    """Compare greedy VAE, stochastic temperature VAE, AR LM, and random library resampling."""
    vae, tok, ckpt = load_vae_model(vae_ckpt, device=device)
    g_cfg = cfg["phase2"]["generator"]
    n_samples = int(g_cfg.get("samples_eval", 128))
    temps = [0.0] + [float(t) for t in g_cfg.get("temperatures", [1.0])]
    seeds = [int(s) for s in cfg["seeds"]]
    chem_cfg = cfg["chemistry"]

    # Check exact-molecule reconstruction on 100 training molecules
    probe = train_smiles[: min(100, len(train_smiles))]
    encoded = [tok.encode(s, pad=True) for s in probe]
    valid_probe = [(s, seq) for s, seq in zip(probe, encoded) if seq is not None]
    exact_recon = 0
    if valid_probe:
        xb = torch.tensor([seq for _, seq in valid_probe], dtype=torch.long, device=device)
        with torch.no_grad():
            mu, _ = vae.encode(xb)
            decoded = vae.decode_latent(mu, tok)
        for (orig_s, _), (_, dec_s) in zip(valid_probe, decoded):
            if dec_s == orig_s:
                exact_recon += 1
    exact_recon_rate = exact_recon / max(1, len(valid_probe))

    rows: list[dict[str, Any]] = []
    for s in seeds:
        torch.manual_seed(s)
        z = torch.randn((n_samples, vae.latent_dim), device=device)
        for temp in temps:
            label = "vae_greedy_T0.0" if temp <= 0.0 else f"vae_stochastic_T{temp:.1f}"
            t0 = time.perf_counter()
            dec = decode_vae_with_temperature(vae, z, tok, temperature=temp)
            elapsed = time.perf_counter() - t0
            rows.append(
                summarize_generated_candidates(
                    [smi for _, smi in dec], train_smiles, labeled_train_smiles, chem_cfg, elapsed, label, s
                )
            )

        if ar_ckpt is not None and ar_ckpt.exists():
            ar_mdl, ar_tok = load_ar_lm(ar_ckpt, device=device)
            t0 = time.perf_counter()
            ar_dec = ar_mdl.sample(n_samples, ar_tok, device=device, temperature=1.0)
            elapsed = time.perf_counter() - t0
            rows.append(
                summarize_generated_candidates(
                    [smi for _, smi in ar_dec], train_smiles, labeled_train_smiles, chem_cfg, elapsed, "autoregressive_lm", s
                )
            )

        rng = np.random.default_rng(s)
        t0 = time.perf_counter()
        idx = rng.choice(len(train_smiles), size=min(n_samples, len(train_smiles)), replace=True)
        resamp = [train_smiles[int(i)] for i in idx]
        elapsed = time.perf_counter() - t0
        rows.append(
            summarize_generated_candidates(
                resamp, train_smiles, labeled_train_smiles, chem_cfg, elapsed, "random_train_resampling", s
            )
        )

    return {
        "exact_canonical_reconstruction_rate": exact_recon_rate,
        "history_tail": ckpt.get("history", [])[-1] if ckpt.get("history") else {},
        "benchmarks": rows,
    }
