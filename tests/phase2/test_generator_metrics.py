"""Phase 2 tests for generator decoding, autoregressive baseline, and exact denominators."""

import torch

from molgenesis.phase2.generator_metrics import (
    SelfiesAutoregressiveLM,
    decode_vae_with_temperature,
    summarize_generated_candidates,
)
from molgenesis.tokenizer import SelfiesTokenizer
from molgenesis.vae import SelfiesVAE


def test_temperature_decoding_and_ar_lm() -> None:
    smiles = ["CCO", "CCCO", "c1ccccc1", "Oc1ccccc1", "CC(=O)O"]
    tok, _ = SelfiesTokenizer.fit(smiles, max_tokens=24)
    vae = SelfiesVAE(vocab_size=tok.vocab_size, embedding_dim=16, hidden_dim=24, latent_dim=8, pad_id=tok.pad_id)
    z = torch.randn((4, 8))
    dec_greedy = decode_vae_with_temperature(vae, z, tok, temperature=0.0)
    dec_stoch = decode_vae_with_temperature(vae, z, tok, temperature=1.0)
    assert len(dec_greedy) == 4 and len(dec_stoch) == 4

    ar = SelfiesAutoregressiveLM(vocab_size=tok.vocab_size, embedding_dim=16, hidden_dim=24, pad_id=tok.pad_id)
    ar_samples = ar.sample(4, tok, device=torch.device("cpu"), temperature=1.0)
    assert len(ar_samples) == 4


def test_generator_denominators() -> None:
    chem_cfg = {
        "domain_version": "2.0.0",
        "allowed_elements": ["C", "H", "N", "O"],
        "min_heavy_atoms": 3,
        "max_heavy_atoms": 50,
        "max_molecular_weight": 700.0,
    }
    res = summarize_generated_candidates(
        candidates=["CCO", "CCO", "c1ccccc1", None],
        train_smiles=["CCO"],
        labeled_train_smiles=["CCO", "c1ccccc1"],
        chem_cfg=chem_cfg,
        elapsed_sec=0.1,
        method_label="test",
        seed=42,
    )
    assert res["n_samples"] == 4
    assert res["valid_count"] == 3
    assert res["unique_accepted_count"] == 2
    assert res["novel_accepted_count"] == 1
