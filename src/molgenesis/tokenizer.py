"""SELFIES tokenization and vocabulary management for molecular generation."""

from __future__ import annotations

from typing import Any

import selfies as sf
from rdkit import Chem

PAD_TOKEN = "<pad>"
BOS_TOKEN = "<bos>"
EOS_TOKEN = "<eos>"
UNK_TOKEN = "<unk>"
SPECIAL_TOKENS = (PAD_TOKEN, BOS_TOKEN, EOS_TOKEN, UNK_TOKEN)


class SelfiesTokenizer:
    """Tokenizer converting canonical SMILES <-> SELFIES token IDs."""

    def __init__(self, token_to_id: dict[str, int], max_tokens: int = 80) -> None:
        self.token_to_id = dict(token_to_id)
        self.id_to_token = {idx: tok for tok, idx in self.token_to_id.items()}
        self.max_tokens = int(max_tokens)
        self.pad_id = self.token_to_id[PAD_TOKEN]
        self.bos_id = self.token_to_id[BOS_TOKEN]
        self.eos_id = self.token_to_id[EOS_TOKEN]
        self.unk_id = self.token_to_id[UNK_TOKEN]

    @property
    def vocab_size(self) -> int:
        return len(self.token_to_id)

    @classmethod
    def fit(
        cls,
        smiles_list: list[str],
        max_tokens: int = 80,
    ) -> tuple["SelfiesTokenizer", dict[str, int]]:
        """Fit SELFIES vocabulary on generator training SMILES only."""
        token_to_id: dict[str, int] = {tok: i for i, tok in enumerate(SPECIAL_TOKENS)}
        stats = {
            "total_input": len(smiles_list),
            "accepted": 0,
            "encode_failed": 0,
            "length_rejected": 0,
        }

        for smi in smiles_list:
            try:
                sf_str = sf.encoder(smi)
                if not sf_str:
                    stats["encode_failed"] += 1
                    continue
                tokens = list(sf.split_selfies(sf_str))
            except Exception:
                stats["encode_failed"] += 1
                continue

            if len(tokens) + 2 > max_tokens:
                stats["length_rejected"] += 1
                continue

            stats["accepted"] += 1
            for tok in tokens:
                if tok not in token_to_id:
                    token_to_id[tok] = len(token_to_id)

        return cls(token_to_id=token_to_id, max_tokens=max_tokens), stats

    def encode(self, smiles: str, pad: bool = True) -> list[int] | None:
        """Encode SMILES to token IDs; returns None if SELFIES encoding fails or exceeds max_tokens."""
        try:
            sf_str = sf.encoder(smiles)
            if not sf_str:
                return None
            tokens = list(sf.split_selfies(sf_str))
        except Exception:
            return None

        if len(tokens) + 2 > self.max_tokens:
            return None

        ids = [self.bos_id] + [self.token_to_id.get(t, self.unk_id) for t in tokens] + [self.eos_id]
        if pad:
            ids.extend([self.pad_id] * (self.max_tokens - len(ids)))
        return ids

    def decode_ids(self, token_ids: list[int]) -> tuple[str, str | None]:
        """Decode token IDs to (selfies_str, canonical_smiles_or_None)."""
        tokens: list[str] = []
        for tid in token_ids:
            if tid == self.eos_id:
                break
            if tid in (self.pad_id, self.bos_id, self.unk_id):
                continue
            tok = self.id_to_token.get(int(tid))
            if tok is not None:
                tokens.append(tok)

        sf_str = "".join(tokens)
        if not sf_str:
            return "", None

        try:
            smi = sf.decoder(sf_str)
            if not smi:
                return sf_str, None
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                return sf_str, None
            can = Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True)
            return sf_str, can
        except Exception:
            return sf_str, None

    def to_dict(self) -> dict[str, Any]:
        return {"token_to_id": self.token_to_id, "max_tokens": self.max_tokens}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SelfiesTokenizer":
        return cls(token_to_id=data["token_to_id"], max_tokens=int(data["max_tokens"]))
