"""Unit tests of the core components. Run with ``python -m pytest tests``."""

import numpy as np
import torch
from torch_geometric.nn import GCNConv
from torch_geometric.utils import to_undirected

from adprompt.encoders import Encoder, Graph
from adprompt.metrics import binary_metrics, multiclass_metrics, select_threshold
from adprompt.model import ADPrompt
from adprompt.prompts import StructureProjector
from adprompt.trainer import TrainConfig, fit


def toy_graph(num_nodes=60, num_edges=200, dim=7, seed=0):
    g = torch.Generator().manual_seed(seed)
    edge_index = torch.randint(num_nodes, (2, num_edges), generator=g)
    edge_index = edge_index[:, edge_index[0] != edge_index[1]]
    edge_index = to_undirected(edge_index, num_nodes=num_nodes)
    x = torch.randn(num_nodes, dim, generator=g)
    return x, edge_index, Graph(edge_index, num_nodes)


def test_gcn_layer_matches_pyg():
    x, edge_index, graph = toy_graph()
    encoder = Encoder(x.size(1), hidden_dim=16, num_layers=1)
    reference = GCNConv(x.size(1), 16)
    reference.lin.weight.data.copy_(encoder.layers[0].lin.weight.data)
    reference.bias.data.copy_(encoder.layers[0].lin.bias.data)
    assert torch.allclose(encoder(x, graph), reference(x, edge_index), atol=1e-5)


def test_structure_prompt_matches_edgewise_definition():
    """Eq. (6): the layer must equal an explicit sum over (h_j + e_ij) messages."""
    x, _, graph = toy_graph()
    layer = Encoder(x.size(1), 16, num_layers=1).layers[0]
    projector = StructureProjector(x.size(1), hidden_dim=8)

    prompts = projector(x, graph)                                  # e_ij per edge
    concat = torch.cat([x[graph.dst], x[graph.src]], dim=-1)       # [h_i || h_j]
    expected_prompts = torch.nn.functional.leaky_relu(projector.w1(concat)) @ projector.w2.weight.t()
    assert torch.allclose(prompts, expected_prompts, atol=1e-5)

    messages = graph.gcn_weight.unsqueeze(-1) * (x[graph.src] + prompts)
    agg = torch.zeros_like(x).index_add_(0, graph.dst, messages) + graph.gcn_self_weight.unsqueeze(-1) * x
    assert torch.allclose(layer(x, graph, projector), layer.lin(agg), atol=1e-5)


def test_parameter_count_and_frozen_encoder():
    x, _, graph = toy_graph(dim=13)
    encoder = Encoder(13, 128, 2)
    before = [p.clone() for p in encoder.parameters()]
    model = ADPrompt(encoder)
    assert not any(p.requires_grad for p in model.encoder.parameters())
    trainable = sum(p.numel() for p in model.trainable_parameters())
    # AFR: 2*Dx*Du + Du + Dx; AMC: 3*D*Dw per layer; linear predictor: D_L + 1.
    assert trainable == (2 * 13 * 64 + 64 + 13) + 3 * 13 * 64 + 3 * 128 * 64 + 129

    logits, h = model(x, graph)
    logits.sum().backward()
    assert all(p.grad is None for p in model.encoder.parameters())
    assert all(torch.equal(a, b) for a, b in zip(before, model.encoder.parameters()))
    assert h.shape == (x.size(0), 128)


def test_ablations_and_backbones():
    x, _, graph = toy_graph()
    for backbone in ("gcn", "sage", "gat", "gin"):
        encoder = Encoder(x.size(1), 16, 2, backbone)
        plain = encoder(x, graph)
        no_prompt = ADPrompt(encoder, use_afr=False, use_amc=False)
        assert torch.allclose(no_prompt.embed(x, graph), plain, atol=1e-6)
        no_amc = ADPrompt(encoder, use_amc=False)
        assert all(p is None for p in no_amc.structure_projectors)
        assert no_amc.embed(x, graph).shape == plain.shape


def test_threshold_and_fairness_metrics():
    y = np.array([0, 0, 0, 1, 1, 1, 0, 1])
    p = np.array([0.1, 0.2, 0.35, 0.7, 0.8, 0.9, 0.3, 0.4])
    s = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    tau = select_threshold(y, p)
    assert 0.35 < tau < 0.4                      # the operating point with TPR=1, FPR=0
    m = binary_metrics(y, p, s, tau)
    # predictions: [0,0,0,1 | 1,1,0,1]; P(y_hat=1|s=0)=0.25, P(y_hat=1|s=1)=0.75
    assert abs(m["dsp"] - 0.5) < 1e-9
    assert abs(m["deo"] - 0.0) < 1e-9            # TPR is 1.0 in both groups
    assert abs(m["acc"] - 1.0) < 1e-9

    prob = np.eye(3)[[0, 1, 2, 0, 1, 2]]
    mc = multiclass_metrics(np.array([0, 1, 2, 0, 1, 2]), prob, np.array([0, 0, 0, 1, 1, 1]))
    assert mc["acc"] == 1.0 and mc["dsp"] == 0.0 and mc["deo"] == 0.0


def test_prediction_leakage():
    from adprompt.metrics import prediction_leakage

    y, s = np.array([0, 1, 0, 1]), np.array([0, 0, 1, 1])
    full = prediction_leakage(y, np.array([0.1, 0.2, 0.8, 0.9]), s)
    assert full["leak_auc"] == 1.0 and full["leak_ks"] == 1.0
    assert prediction_leakage(y, np.array([0.9, 0.8, 0.2, 0.1]), s)["leak_auc"] == 1.0   # the direction does not matter
    none = prediction_leakage(y, np.full(4, 0.5), s)
    assert none["leak_auc"] == 0.5 and none["leak_ks"] == 0.0


def test_training_loop_runs():
    torch.manual_seed(0)
    x, edge_index, graph = toy_graph(num_nodes=120, num_edges=500)

    class Data:
        pass

    data = Data()
    data.x, data.s = x, (x[:, 0] > 0).long()
    data.y = (x[:, 1] + 0.5 * x[:, 0] > 0).long()
    data.num_classes = 2
    perm = torch.randperm(120)
    split = {"train": perm[:72], "val": perm[72:96], "test": perm[96:], "shots": perm[:20]}
    model = ADPrompt(Encoder(x.size(1), 16, 2))
    result = fit(model, data, graph, split, TrainConfig(epochs=20, lam=1.0))
    assert 0.0 <= result["test_acc"] <= 1.0 and 0.0 <= result["test_dsp"] <= 1.0
    assert result["num_trainable"] > 0 and 0.0 <= result["probe_auc"] <= 1.0
    assert 0.5 <= result["leak_auc"] <= 1.0


def test_baselines_run():
    from baselines.methods import FAIRNESS_AWARE, PROMPT_BASELINES, linear_probe

    torch.manual_seed(0)
    x, edge_index, graph = toy_graph(num_nodes=120, num_edges=500)

    class Data:
        pass

    data = Data()
    data.x, data.s = x, (x[:, 0] > 0).long()
    data.y = (x[:, 1] + 0.5 * x[:, 0] > 0).long()
    data.num_classes = 2
    perm = torch.randperm(120)
    split = {"train": perm[:72], "val": perm[72:96], "test": perm[96:], "shots": perm[:20]}
    for name, cls in PROMPT_BASELINES.items():
        encoder = Encoder(x.size(1), 16, 2)
        frozen = [p.clone() for p in encoder.parameters()]
        model = cls(encoder, 2)
        model.setup(data, graph, split)
        result = fit(model, data, graph, split, TrainConfig(epochs=10, lam=5.0 if name in FAIRNESS_AWARE else 0.0))
        assert 0.0 <= result["test_acc"] <= 1.0, name
        assert all(torch.equal(a, b) for a, b in zip(frozen, encoder.parameters())), name   # encoder stays frozen
    probe = linear_probe(Encoder(x.size(1), 16, 2), data, graph, split)
    assert 0.0 <= probe["test_acc"] <= 1.0 and probe["best_epoch"] == 0
