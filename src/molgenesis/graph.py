"""Molecular graph featurization and batching in plain PyTorch."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from rdkit import Chem

ATOM_ELEMENTS = ("C", "N", "O", "S", "F", "Cl", "Br", "I", "P", "B")
DEGREES = (0, 1, 2, 3, 4, 5)
FORMAL_CHARGES = (-2, -1, 0, 1, 2)
HYBRIDIZATIONS = (
    Chem.rdchem.HybridizationType.SP,
    Chem.rdchem.HybridizationType.SP2,
    Chem.rdchem.HybridizationType.SP3,
    Chem.rdchem.HybridizationType.SP3D,
    Chem.rdchem.HybridizationType.SP3D2,
)
H_COUNTS = (0, 1, 2, 3, 4)
CHIRAL_TAGS = (
    Chem.rdchem.ChiralType.CHI_UNSPECIFIED,
    Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CW,
    Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CCW,
)

BOND_TYPES = (
    Chem.rdchem.BondType.SINGLE,
    Chem.rdchem.BondType.DOUBLE,
    Chem.rdchem.BondType.TRIPLE,
    Chem.rdchem.BondType.AROMATIC,
)
BOND_STEREOS = (
    Chem.rdchem.BondStereo.STEREONONE,
    Chem.rdchem.BondStereo.STEREOANY,
    Chem.rdchem.BondStereo.STEREOZ,
    Chem.rdchem.BondStereo.STEREOE,
)

ATOM_FEAT_DIM = (
    (len(ATOM_ELEMENTS) + 1)
    + (len(DEGREES) + 1)
    + (len(FORMAL_CHARGES) + 1)
    + (len(HYBRIDIZATIONS) + 1)
    + (len(H_COUNTS) + 1)
    + (len(CHIRAL_TAGS) + 1)
    + 2
)  # 42
BOND_FEAT_DIM = (len(BOND_TYPES) + 1) + (len(BOND_STEREOS) + 1) + 2  # 12


def _one_hot_with_unknown(value: object, choices: tuple[object, ...]) -> list[float]:
    vec = [0.0] * (len(choices) + 1)
    try:
        idx = choices.index(value)
    except ValueError:
        idx = len(choices)
    vec[idx] = 1.0
    return vec


def atom_features(atom: Chem.Atom) -> list[float]:
    """Encode an RDKit Atom into a fixed-size feature vector with unknown buckets."""
    feats: list[float] = []
    feats.extend(_one_hot_with_unknown(atom.GetSymbol(), ATOM_ELEMENTS))
    feats.extend(_one_hot_with_unknown(atom.GetTotalDegree(), DEGREES))
    feats.extend(_one_hot_with_unknown(atom.GetFormalCharge(), FORMAL_CHARGES))
    feats.extend(_one_hot_with_unknown(atom.GetHybridization(), HYBRIDIZATIONS))
    feats.extend(_one_hot_with_unknown(atom.GetTotalNumHs(), H_COUNTS))
    feats.extend(_one_hot_with_unknown(atom.GetChiralTag(), CHIRAL_TAGS))
    feats.append(1.0 if atom.GetIsAromatic() else 0.0)
    feats.append(1.0 if atom.IsInRing() else 0.0)
    return feats


def bond_features(bond: Chem.Bond) -> list[float]:
    """Encode an RDKit Bond into a fixed-size feature vector with unknown buckets."""
    feats: list[float] = []
    feats.extend(_one_hot_with_unknown(bond.GetBondType(), BOND_TYPES))
    feats.extend(_one_hot_with_unknown(bond.GetStereo(), BOND_STEREOS))
    feats.append(1.0 if bond.GetIsConjugated() else 0.0)
    feats.append(1.0 if bond.IsInRing() else 0.0)
    return feats


@dataclass
class MolGraph:
    x: torch.Tensor
    edge_index: torch.Tensor
    edge_attr: torch.Tensor
    num_nodes: int


@dataclass
class BatchedGraph:
    x: torch.Tensor
    edge_index: torch.Tensor
    edge_attr: torch.Tensor
    batch: torch.Tensor
    num_graphs: int
    targets: torch.Tensor | None = None

    def to(self, device: torch.device) -> "BatchedGraph":
        return BatchedGraph(
            x=self.x.to(device),
            edge_index=self.edge_index.to(device),
            edge_attr=self.edge_attr.to(device),
            batch=self.batch.to(device),
            num_graphs=self.num_graphs,
            targets=self.targets.to(device) if self.targets is not None else None,
        )


def mol_to_graph(mol: Chem.Mol) -> MolGraph:
    """Convert an RDKit Mol into a MolGraph with bidirectional edges."""
    num_atoms = mol.GetNumAtoms()
    if num_atoms == 0:
        raise ValueError("Cannot convert empty molecule (0 atoms) to graph.")

    x = torch.tensor([atom_features(atom) for atom in mol.GetAtoms()], dtype=torch.float32)
    src: list[int] = []
    dst: list[int] = []
    e_feats: list[list[float]] = []

    for bond in mol.GetBonds():
        u = bond.GetBeginAtomIdx()
        v = bond.GetEndAtomIdx()
        bf = bond_features(bond)
        src.extend([u, v])
        dst.extend([v, u])
        e_feats.extend([bf, bf])

    if src:
        edge_index = torch.tensor([src, dst], dtype=torch.long)
        edge_attr = torch.tensor(e_feats, dtype=torch.float32)
    else:
        edge_index = torch.zeros((2, 0), dtype=torch.long)
        edge_attr = torch.zeros((0, BOND_FEAT_DIM), dtype=torch.float32)

    return MolGraph(x=x, edge_index=edge_index, edge_attr=edge_attr, num_nodes=num_atoms)


def smiles_to_graph(smiles: str) -> MolGraph:
    """Parse SMILES and convert to MolGraph."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES for graph conversion: {smiles!r}")
    return mol_to_graph(mol)


def collate_mol_graphs(
    graphs: list[MolGraph],
    targets: list[float] | None = None,
) -> BatchedGraph:
    """Collate disconnected MolGraphs into a single BatchedGraph."""
    if not graphs:
        raise ValueError("Cannot collate an empty list of graphs.")

    xs: list[torch.Tensor] = []
    edge_indices: list[torch.Tensor] = []
    edge_attrs: list[torch.Tensor] = []
    batches: list[torch.Tensor] = []

    node_offset = 0
    for g_idx, g in enumerate(graphs):
        xs.append(g.x)
        if g.edge_index.numel() > 0:
            edge_indices.append(g.edge_index + node_offset)
            edge_attrs.append(g.edge_attr)
        batches.append(torch.full((g.num_nodes,), g_idx, dtype=torch.long))
        node_offset += g.num_nodes

    x_cat = torch.cat(xs, dim=0)
    batch_cat = torch.cat(batches, dim=0)
    if edge_indices:
        ei_cat = torch.cat(edge_indices, dim=1)
        ea_cat = torch.cat(edge_attrs, dim=0)
    else:
        ei_cat = torch.zeros((2, 0), dtype=torch.long)
        ea_cat = torch.zeros((0, BOND_FEAT_DIM), dtype=torch.float32)

    y_tensor = (
        torch.tensor(targets, dtype=torch.float32).unsqueeze(-1)
        if targets is not None
        else None
    )
    return BatchedGraph(
        x=x_cat,
        edge_index=ei_cat,
        edge_attr=ea_cat,
        batch=batch_cat,
        num_graphs=len(graphs),
        targets=y_tensor,
    )
