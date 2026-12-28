import pytest
import torch

from dynamic_model import AdaptiveConfig, DynamicLM, trace


@pytest.fixture(autouse=True)
def deterministic():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    torch.manual_seed(42)
    yield
    torch.set_num_threads(old)


def make(mode="ponder", **kw):
    return DynamicLM(
        AdaptiveConfig(
            variant="B4",
            d_model=24,
            n_heads=4,
            n_kv_heads=2,
            d_ff=48,
            vocab_size=23,
            mode=mode,
            **kw,
        )
    )


@pytest.mark.parametrize("mode", ["ponder", "budget"])
@pytest.mark.parametrize("hard", [True, False])
@torch.no_grad()
def test_prefix(mode, hard):
    model = make(mode, use_qk_norm=True).train(not hard)
    ids = torch.randint(23, (3, 20))
    ref = model(ids)
    errors = dict.fromkeys(["logits", "loops", "continuation"], 0.0)
    suffix = errors.copy()
    for cut in [1, 5, 10, 17]:
        alt = ids.clone()
        alt[:, cut:] = (alt[:, cut:] + torch.randint(1, 23, alt[:, cut:].shape)) % 23
        for other in [model(alt), model(ids[:, :cut])]:
            for key in errors:
                a, b = ref[key][:, :cut], other[key][:, :cut]
                errors[key] = max(errors[key], (a - b).abs().max().item())
                if other["loops"].shape == ids.shape:
                    suffix[key] = max(suffix[key], (a - b).abs().max().item())
                torch.testing.assert_close(a, b, rtol=0, atol=1e-6)
                if key == "continuation":
                    assert torch.equal(a >= 0.5, b >= 0.5)
    print(mode, hard, "suffix", suffix, "combined", errors)


@pytest.mark.parametrize("mode", ["ponder", "budget"])
def test_grad(mode):
    model = make(mode)
    ids = torch.randint(23, (4, 11))
    out = model(ids, ids.roll(-1, 1))
    out["ce"].backward()
    for p in [
        model.router[1].weight,
        model.blocks[1].qkv.weight,
        model.depth,
        model.gate,
    ]:
        assert torch.isfinite(p.grad).all() and p.grad.norm() > 0
    assert (model.depth.grad.norm(dim=1) > 0).all()


def test_ponder_learning():
    means = []
    ids = torch.randint(23, (4, 10))
    for weight in [0.0, 0.1, 1.0]:
        torch.manual_seed(7)
        model = make(ponder_weight=weight)
        opt = torch.optim.SGD(model.router.parameters(), lr=0.03)
        for _ in range(25):
            out = model(ids, ids.roll(-1, 1))
            model.zero_grad()
            out["loss"].backward()
            opt.step()
        means.append(model(ids)["mean_loops"].item())
    print("ponder", means)
    assert means[0] > means[1] > means[2]


def test_budget():
    ids = torch.randint(23, (3, 12))
    for target in [1.2, 3.4]:
        torch.manual_seed(42)
        model = make("budget")
        model.config.target_loops = target
        opt = torch.optim.Adam(model.router.parameters(), lr=0.02)
        for _ in range(160):
            model.zero_grad()
            model(ids)["cost"].backward()
            opt.step()
        assert abs(model(ids)["mean_loops"].item() - target) < 0.05


@torch.no_grad()
def test_trace_and_sparse_equivalence():
    model = make(tau=0.35).eval()
    ids = torch.randint(23, (2, 8))
    sparse = model(ids)
    dense = model(ids, sparse=False)
    for key in ("loops", "logits", "continuation"):
        torch.testing.assert_close(sparse[key], dense[key], atol=1e-6, rtol=0)
    words = ["a", "b", "c", "d", "e", "f", "g", "h"]
    rows = trace(words, sparse, row=1)
    print(rows)
    assert [r["token"] for r in rows] == words
    assert len(set(sparse["loops"].flatten().tolist())) > 1
    assert sparse["mean_loops"] == sparse["loops"].float().mean()
    for tau, n in [(0.0, 4), (1.0, 1)]:
        model.config.tau = tau
        assert (model(ids)["loops"] == n).all()
