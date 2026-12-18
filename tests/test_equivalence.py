"""Check 5: vectorised rule matrix == loop; fast R-GCN / RGAT == PyG (outputs and gradients)."""
import numpy as np
import torch
from torch_geometric.nn import RGATConv, RGCNConv

from rexgnn.cv import get_split, make_splits, model_seed, stage1_train_encoder, stage2_explain, stage3_rules, rules_for_training, prepare_rules
from rexgnn.explain import explanation_index
from rexgnn.models import build_fast_rgcn_index, fast_rgat, fast_rgcn, rgcn_reference
from rexgnn.rules import soft_rule_matrix, soft_rule_matrix_loop


def grads(out, params):
    return torch.autograd.grad((out * out).sum(), params, allow_unused=True)


def assert_close_grads(ga, gb, tol):
    for a, b in zip(ga, gb):
        if a is None or b is None:
            assert a is None and b is None
            continue
        assert ((a - b).abs().max() / (a.abs().max() + 1e-12)).item() < tol


def test_fast_rgcn_matches_pyg(d1):
    idx = build_fast_rgcn_index(d1.edge_index, d1.edge_type, d1.num_nodes)
    torch.manual_seed(0)
    conv = RGCNConv(64, 64, d1.num_relations)
    x = torch.randn(d1.num_nodes, 64, requires_grad=True)
    params = [x] + list(conv.parameters())
    a = conv(x, d1.edge_index, d1.edge_type)
    b = fast_rgcn(conv, x, idx)
    assert (a - b).abs().max().item() < 1e-5
    assert_close_grads(grads(a, params), grads(b, params), 1e-5)


def test_fast_rgcn_masked_matches_reference(d1):
    idx = build_fast_rgcn_index(d1.edge_index, d1.edge_type, d1.num_nodes)
    torch.manual_seed(1)
    conv = RGCNConv(64, 64, d1.num_relations)
    x = torch.randn(d1.num_nodes, 64, requires_grad=True)
    mask = torch.rand(d1.num_edges, requires_grad=True)
    params = [x, mask] + list(conv.parameters())
    a = rgcn_reference(conv, x, d1.edge_index, d1.edge_type, mask)
    b = fast_rgcn(conv, x, idx, mask)
    assert (a - b).abs().max().item() < 1e-5
    assert_close_grads(grads(a, params), grads(b, params), 1e-5)
    # unmasked reference equals PyG too
    assert (rgcn_reference(conv, x, d1.edge_index, d1.edge_type) - conv(x, d1.edge_index, d1.edge_type)).abs().max() < 1e-5


def test_fast_rgat_matches_pyg(d1, pe_typed):
    for g in (d1, pe_typed):
        idx = build_fast_rgcn_index(g.edge_index, g.edge_type, g.num_nodes)
        torch.manual_seed(0)
        conv = RGATConv(64, 64, g.num_relations)
        x = torch.randn(g.num_nodes, 64, requires_grad=True)
        params = [x] + list(conv.parameters())
        a = conv(x, g.edge_index, g.edge_type)
        b = fast_rgat(conv, x, g.edge_index, g.edge_type, idx)
        assert (a - b).abs().max().item() < 1e-5
        assert_close_grads(grads(a, params), grads(b, params), 1e-5)


def test_rule_matrix_vectorised_matches_loop(cfg, d1):
    """On one real fold: the K=6 Greedy and Beam rules, with z from a trained model."""
    c = dict(cfg, model=dict(cfg["model"], epochs=20))
    split = get_split(make_splits(d1.labels, c), 1)
    model, _, preds = stage1_train_encoder(d1, split, "rgcn", model_seed(0, 1), c)
    s2 = stage2_explain(d1, model, split, model_seed(0, 1), c, explanation_index(d1, c["explanation"]))
    s3 = stage3_rules(d1, s2["conditions"]["trained"], preds, split, c)
    rules = rules_for_training(s3, "greedy") + rules_for_training(s3, "beam")
    packed, fire = prepare_rules(d1, rules, c)
    model.train()
    _, _, ns, es = model(d1.edge_index, d1.edge_type)
    z = (es + ns[d1.edge_index[1]]).detach().requires_grad_(True)
    a = soft_rule_matrix(packed["matches"], packed["conds"], z)
    b = soft_rule_matrix_loop(packed["matches"], packed["conds"], z)
    assert a.shape == b.shape == (d1.n_samples, len(rules))
    assert (a - b).abs().max().item() < 1e-6
    # activation > 0 only where the rule fires structurally (a firing cell can underflow to 0 in float32)
    positive = a.detach().numpy() > 0
    assert not (positive & ~fire).any()
    w = torch.randn_like(a)
    ga, = torch.autograd.grad((a * w).sum(), z)
    gb, = torch.autograd.grad((b * w).sum(), z)
    assert (ga - gb).abs().max().item() < 1e-6
