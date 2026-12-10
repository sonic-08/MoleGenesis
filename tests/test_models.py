"""Unit tests for baseline models, GNN training/gradients, and SELFIES VAE."""

import numpy as np
import torch

from molgenesis.gnn import CompactGNN, TargetScaler
from molgenesis.graph import collate_mol_graphs, smiles_to_graph
from molgenesis.tokenizer import SelfiesTokenizer
from molgenesis.vae import SelfiesVAE, vae_loss_function


def test_target_scaler_roundtrip() -> None:
    y = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    scaler = TargetScaler.fit(y)
    z = scaler.transform(y)
    assert np.allclose(np.mean(z), 0.0, atol=1e-6)
    assert np.allclose(scaler.inverse_transform(z), y, atol=1e-6)


def test_gnn_finite_gradients_and_overfit_tiny_batch() -> None:
    torch.manual_seed(42)
    graphs = [smiles_to_graph(s) for s in ["CCO", "CCCO", "c1ccccc1", "Oc1ccccc1"]]
    targets = np.array([-0.5, -1.0, -2.0, -1.2], dtype=np.float32)
    scaler = TargetScaler.fit(targets)
    bg = collate_mol_graphs(graphs, scaler.transform(targets).tolist())

    model = CompactGNN(hidden_dim=32, message_steps=2, dropout=0.0)
    opt = torch.optim.AdamW(model.parameters(), lr=0.02)
    loss_fn = torch.nn.MSELoss()

    losses = []
    for _ in range(30):
        opt.zero_grad()
        pred = model(bg)
        loss = loss_fn(pred, bg.targets)
        loss.backward()
        for p in model.parameters():
            if p.grad is not None:
                assert torch.isfinite(p.grad).all()
        opt.step()
        losses.append(float(loss.item()))

    assert losses[-1] < losses[0] * 0.25


def test_selfies_tokenizer_and_vae_loss() -> None:
    smiles = ["CCO", "CCCO", "c1ccccc1", "Oc1ccccc1", "CC(=O)O"]
    tok, stats = SelfiesTokenizer.fit(smiles, max_tokens=32)
    assert stats["accepted"] == len(smiles)

    seqs = [tok.encode(s, pad=True) for s in smiles]
    xb = torch.tensor(seqs, dtype=torch.long)
    vae = SelfiesVAE(vocab_size=tok.vocab_size, embedding_dim=16, hidden_dim=24, latent_dim=8, pad_id=tok.pad_id)
    logits, mu, logvar = vae(xb)
    loss, recon, kl = vae_loss_function(logits, xb[:, 1:], mu, logvar, pad_id=tok.pad_id, kl_weight=0.5)
    assert torch.isfinite(loss) and torch.isfinite(recon) and torch.isfinite(kl)

    z = torch.zeros((2, 8))
    decoded = vae.decode_latent(z, tok)
    assert len(decoded) == 2
