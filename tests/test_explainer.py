"""Check 4: after head training the classifier predictions are unchanged and only head parameters changed."""
import copy

import numpy as np
import torch

from rexgnn.cv import get_split, make_splits, model_seed
from rexgnn.explain import train_explainer_heads
from rexgnn.train import predict, train_model


def test_only_heads_change(cfg, d1):
    c = dict(cfg, model=dict(cfg["model"], epochs=10), explainer=dict(cfg["explainer"], epochs=30))
    split = get_split(make_splits(d1.labels, c), 1)
    model, _ = train_model(d1, split, "rgcn", model_seed(0, 1), c)
    before = copy.deepcopy(model.state_dict())
    preds_before = predict(model, d1)
    info = train_explainer_heads(model, d1, split["train"], c)
    assert info["predictions_unchanged"] and info["only_heads_changed"]
    assert np.array_equal(preds_before, predict(model, d1))
    after = model.state_dict()
    for name in before:
        same = torch.equal(before[name], after[name])
        if name.startswith(("node_scorer", "edge_scorer")):
            assert not same, f"head {name} did not train"
        else:
            assert same, f"{name} changed"


def test_untrained_heads_are_at_initialisation(cfg, d1):
    """The baseline loss never reaches the heads, so after training they equal a fresh init."""
    from rexgnn.models import build_model
    from rexgnn.train import set_seed
    c = dict(cfg, model=dict(cfg["model"], epochs=5))
    split = get_split(make_splits(d1.labels, c), 1)
    model, _ = train_model(d1, split, "rgcn", model_seed(0, 1), c)
    set_seed(model_seed(0, 1))
    fresh = build_model("rgcn", d1, c)
    for name, p in fresh.state_dict().items():
        if name.startswith(("node_scorer", "edge_scorer")):
            assert torch.equal(p, model.state_dict()[name])
