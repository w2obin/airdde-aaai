from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torch.utils.data import default_collate
from torch_geometric.nn import ChebConv

from data_loader import Windows, prepare
from dde import solve
from experiment import (
    DEFAULT_CONFIG,
    build_model,
    config,
    huber,
    metrics,
    profile,
    requires_weather,
)
from transport import CachedChebConv, LocalMemoryModule, Transport


def test_graph():
    e = torch.tensor([[0, 0, 1], [1, 2, 2]])
    a = torch.tensor([[1, 90, 90], [1, 91, 90], [1, 80, 90]])
    g = Transport(e, a, 3, [5, 180], [5, 90])
    w = torch.zeros(5, 3, 2)
    w[:, 0] = torch.tensor([[10, 270], [11, 270], [11, 90], [11, 180], [0, 270]])
    z = (w - g.mean) / g.std
    active = g.reachable(z)
    assert active.dtype == torch.bool and active.tolist() == [
        [1, 0, 0],
        [1, 1, 0],
        [0, 0, 0],
        [0, 0, 0],
        [0, 0, 0],
    ]
    z[0, 1, 0] = 100
    assert g.reachable(z)[0, 0]
    seq = z[:, None].repeat(2, 2, 1, 1)
    seq[:, 1] = z[4]
    graphs = g(seq[:5], seq[5:])
    assert torch.equal(graphs[:, 0], g.reachable(seq[1:7, 0])) and not graphs[:, 1].any()
    assert g.operator(active)[0, 1, 0] == -1 and g.operator(active)[0, 0, 1] == 0
    edges = torch.stack([torch.arange(10), torch.full((10,), 10)])
    many = Transport(edges, torch.tensor([[1.0, 10.0, 90.0]] * 10), 11, [0, 0], [1, 1])
    mask = torch.ones(2, 10, dtype=torch.bool)
    mask[0, 9] = False
    mask[1] = False
    neighbors, valid = many.neighbors(mask)
    assert valid[0, 10].sum() == 10 and valid[1].sum() == 11
    attention = LocalMemoryModule(4, 3)
    h = torch.randn(2, 4, 11, 4, requires_grad=True)
    y = attention(h, neighbors, valid)
    (grad,) = torch.autograd.grad(y[0, 10].sum(), h)
    assert torch.isfinite(y).all() and (grad[0, 1:, :9].abs().sum(-1) > 0).all()
    assert (
        grad[0, :, 9].abs().sum() == 0 and grad[1].abs().sum() == 0 and grad[:, 0].abs().sum() == 0
    )
    changed = h.detach().clone()
    changed[:, :, 9] += 10
    torch.testing.assert_close(attention(changed, neighbors, valid)[:, 10], y[:, 10])
    print(
        "PASS wind units, direction, equality, lag, batch isolation, >8 neighbors, self-only, masking"
    )


def check_conv(net):
    g = net.transport
    assert tuple(g.edges.shape) == (2, 3834)
    active = torch.rand(2, 3834) < 0.11
    active[1] = False
    operators = g.operator(active)
    for norm in ("rw", "sym"):
        ref = ChebConv(4, 5, K=3, normalization=norm)
        fast = CachedChebConv(4, 5, K=3, normalization=norm)
        fast.load_state_dict(ref.state_dict())
        x = torch.randn(2, 184, 4, requires_grad=True)
        op = operators if norm == "rw" else net.field.diff_op
        weights = active.float() if norm == "rw" else net.field.diff_weights.expand(2, -1)
        expected = torch.stack(
            [ref(xx, g.edges, ww, lambda_max=2) for xx, ww in zip(x, weights, strict=True)]
        )
        out = fast(x, op)
        torch.testing.assert_close(out, expected, atol=5e-6, rtol=1e-5)
        torch.testing.assert_close(
            torch.autograd.grad(out.sum(), x)[0],
            torch.autograd.grad(expected.sum(), x)[0],
            atol=5e-6,
            rtol=1e-5,
        )
    print("PASS cached ChebConv vs PyG: forward and input gradients for rw and sym")


def test_intervals():
    def delay_only(h, delayed, op, weather):
        return delayed * op

    c = torch.tensor(1.0, dtype=torch.double, requires_grad=True)
    weights = torch.ones(3, dtype=torch.double)
    out = solve(delay_only, c.expand(2, 1), weights, weights, 1, 1.0)
    torch.testing.assert_close(out[:, 0], c.new_tensor([2.0, 3.5, 37 / 6]))
    out[-1].sum().backward()
    torch.testing.assert_close(c.grad, c.new_tensor(37 / 6))
    op = torch.ones(5, dtype=torch.double)
    h = torch.ones(4, 1, dtype=torch.double, requires_grad=True)
    z = solve(delay_only, h, op, op, 3, 1.0)
    torch.testing.assert_close(z[:, 0], h.new_tensor([2, 3, 4, 5.5, 8]))
    for vals, expected in [([0, 2, 4, 1], 2.0), ([4, 2, 0, 1], 4.0)]:
        hist = h.new_tensor(vals).view(4, 1)
        torch.testing.assert_close(
            solve(delay_only, hist, op, op, 3, 1.0)[0], h.new_tensor([expected])
        )

    def evolve(hist, edges):
        return solve(delay_only, hist, edges, edges, 3, 0.04)

    assert torch.autograd.gradcheck(evolve, (h, op.requires_grad_()), eps=1e-6, atol=1e-6)
    unchanged = solve(delay_only, h, op * 0, op, 3, 1.0)
    torch.testing.assert_close(unchanged, h[-1].expand(5, 1))
    switches = solve(lambda x, d, a, w: a + x * 0, h, h.new_tensor([1, 0, 3]), op[:3], 3, 0.25)
    torch.testing.assert_close(switches[:, 0], h.new_tensor([1.25, 1.25, 2]))
    print(
        "PASS analytic DDE, predicted-history feedback, lag order, graph switches, finite-difference gradients"
    )


def test_protocols():
    stats = SimpleNamespace(
        mean=np.array([50, 288, 97000, 67, 15, 161.0]), std=np.array([48, 10, 5700, 23, 8.5, 104.0])
    )
    raw = np.random.default_rng(2024).normal(size=(48, 184, 18))
    raw[..., [3, 9, 6, -1]] = raw[..., [3, 9, 6, -1]] * [10, 5700, 23, 10] + [288, 97000, 67, 50]
    raw[..., :2] *= 4
    h = Windows(raw, stats.mean, stats.std, False)
    f = Windows(raw, stats.mean, stats.std, True)
    assert set(h[0]) == {"history", "target"} and len(h) == 1
    invalid = raw.copy()
    invalid[24:, :, :-1] = np.nan
    isolated = Windows(invalid, stats.mean, stats.std, False)
    for key in h[0]:
        np.testing.assert_array_equal(h[0][key], isolated[0][key])
    batch = default_collate([f[0]])
    inputs, y = prepare(batch, "cpu")
    x, w = inputs["x"], inputs["weather"]
    assert x.shape == (24, 1, 184, 6) and w.shape == (24, 1, 184, 5) and y.shape == (24, 1, 184)
    batch["target"] = torch.full_like(batch["target"], torch.nan)
    modified, labels = prepare(batch, "cpu")
    assert labels.isnan().all() and set(inputs) == {"x", "weather"}
    for key in inputs:
        assert torch.equal(inputs[key], modified[key])
    cfg = config(DEFAULT_CONFIG)
    assert profile(cfg) == "run" and requires_weather(cfg)
    for source in ("daily_repeat", "weather"):
        for adv in ("persistence", "weather"):
            cfg = config(DEFAULT_CONFIG)
            cfg["model"].update(source_weather_mode=source, advection_weather_mode=adv)
            needs_input = "weather" in (source, adv)
            assert requires_weather(cfg) == needs_input
            assert profile(cfg) == ("run" if source == adv == "weather" else "custom")
            net = build_model(cfg, stats)
            net.eval()
            a, b = net.weather_inputs(x, w)
            assert torch.equal(a, w if source == "weather" else x[-8:, ..., 1:].repeat(3, 1, 1, 1))
            assert torch.equal(b, w if adv == "weather" else x[-1:, ..., 1:].expand_as(w))
            if (source == "weather") != (adv == "weather"):
                continue
            assert sum(p.numel() for p in net.parameters()) == 223969
            assert net.glo_memory["Memory"].shape == (16, 64)
            if not needs_input:
                check_conv(net)
                with torch.no_grad():
                    assert torch.equal(net(x), net(x, torch.full_like(w, float("nan"))))
            else:
                for bad in (
                    None,
                    y[..., None],
                    torch.cat((w, y[..., None]), -1),
                    torch.full_like(w, torch.nan),
                ):
                    try:
                        net.weather_inputs(x, bad)
                    except ValueError:
                        continue
                    raise AssertionError("Invalid input accepted")
                check_decoder(net, inputs)
            output = net(**inputs)
            loss = huber(output * 48 + 50, y * 48 + 50, 1.0)
            loss.backward()
            assert output.shape == y.shape and torch.isfinite(loss)
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
    print("PASS default configuration, label isolation, finite gradients and input modes")


@torch.no_grad()
def check_decoder(net, inputs):
    x, w = inputs["x"], inputs["weather"]
    trace = []
    pairs = []

    def capture(field, history, ops, factors, tau, dt):
        assert torch.equal(factors, w)
        winds = torch.cat((x[-3:, ..., -2:], w[:-3, ..., -2:]))
        expected = net.transport.operator(net.transport.reachable(winds))
        torch.testing.assert_close(ops, expected)
        states = solve(field, history, ops, factors, tau, dt)
        trace.extend([history[-1], *states])
        return states

    def record(module, args):
        cur, prev, graphs = args
        assert cur.shape[-1] == 64 and len(graphs) == 1
        pairs.append((cur, prev[0]))

    hook = net.decoder.register_forward_pre_hook(record)
    try:
        with patch("model.solve", capture):
            net(**inputs)
    finally:
        hook.remove()
    assert len(pairs) == 24
    for i, (cur, prev) in enumerate(pairs):
        assert torch.equal(cur, trace[i + 1]) and torch.equal(prev, trace[i])
    print("PASS 3-step wind lag, 24 adjacent solver pairs and no direct decoder weather")


def test_metrics():
    p = torch.tensor([100.0, 1.5, 1.0, 5.0], requires_grad=True)
    y = torch.tensor([0.0, 1.0, 2.0, 3.0])
    loss = huber(p, y, 1.0)
    loss.backward()
    torch.testing.assert_close(p.grad, torch.tensor([0.0, 0.5, -1.0, 1.0]) / 3)
    stats = metrics(
        torch.tensor([9.0, 1.0, 3.0]).repeat(24, 1, 1),
        torch.tensor([0.0, 1.0, 1.0]).repeat(24, 1, 1),
    )
    assert abs(stats["overall"]["smape_masked"] - 0.5) < 1e-6 and stats["overall"]["valid"] == 48
    print("PASS masked Huber and SMAPE")


if __name__ == "__main__":
    torch.manual_seed(2024)
    torch.set_num_threads(2)
    test_graph()
    test_intervals()
    test_metrics()
    test_protocols()
