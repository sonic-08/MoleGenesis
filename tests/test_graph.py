"""Unit tests for molecular graph featurization, batching, and permutation invariance."""

import torch

from molgenesis.gnn import CompactGNN
from molgenesis.graph import (
    ATOM_FEAT_DIM,
    BOND_FEAT_DIM,
    MolGraph,
    collate_mol_graphs,
    smiles_to_graph,
)


def test_graph_dimensions_and_batching() -> None:
    g1 = smiles_to_graph("CCO")
    g2 = smiles_to_graph("c1ccccc1")
    assert g1.x.shape == (3, ATOM_FEAT_DIM)
    assert g1.edge_attr.shape[1] == BOND_FEAT_DIM
    assert g1.edge_index.shape[1] == 4  # 2 bonds * 2 directions

    bg = collate_mol_graphs([g1, g2], targets=[-0.5, -2.1])
    assert bg.num_graphs == 2
    assert bg.x.shape[0] == g1.num_nodes + g2.num_nodes
    assert bg.targets is not None and bg.targets.shape == (2, 1)


def test_gnn_permutation_invariance() -> None:
    torch.manual_seed(0)
    model = CompactGNN(hidden_dim=32, message_steps=2, dropout=0.0)
    model.eval()

    g = smiles_to_graph("CCO")
    perm = torch.tensor([2, 0, 1], dtype=torch.long)
    inv_perm = torch.argsort(perm)

    g_perm = MolGraph(
        x=g.x[perm],
        edge_index=inv_perm[g.edge_index],
        edge_attr=g.edge_attr,
        num_nodes=g.num_nodes,
    )

    out1 = model(collate_mol_graphs([g]))
    out2 = model(collate_mol_graphs([g_perm]))
    assert torch.allclose(out1, out2, atol=1e-5)
