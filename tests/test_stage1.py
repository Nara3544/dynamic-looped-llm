import json
import sys

import numpy as np
import pytest
import torch

from scripts import generate, prepare_data, train
from src.model import LM, Config

torch.set_num_threads(1)


@pytest.mark.parametrize(
    "variant,count",
    [("A", 38545920), ("B2", 26483200), ("A-small", 26483200), ("B4", 20451840)],
)
def test_full_model(variant, count):
    m = LM(Config(variant))
    assert sum(p.numel() for p in m.parameters()) == count
    x = torch.randint(16384, (1, 8))
    assert m(x).shape == (1, 8, 16384)
    m(x, x).backward()
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters()
    )


@pytest.mark.parametrize(
    "variant,extra",
    [(v, False) for v in ("A", "B2", "A-small", "B4")] + [("B2", True), ("B4", True)],
)
@torch.no_grad()
def test_causal(variant, extra):
    m = LM(
        Config(
            variant, use_input_injection=extra, use_depth_emb=extra, use_qk_norm=extra
        )
    ).eval()
    if extra:
        m.gate.fill_(0.25)
    x = torch.randint(16384, (2, 13))
    y = x.clone()
    y[:, 7:] = (y[:, 7:] + 1) % 16384
    a, b = m(x), m(y)
    assert torch.equal(a[:, :7], b[:, :7])
    assert not torch.equal(a[:, 7:], b[:, 7:])


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    path = tmp_path_factory.mktemp("data")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(
            sys,
            "argv",
            ["prepare", "--dummy", "--target-tokens", "20000", "--out", str(path)],
        )
        prepare_data.main()
    return path


def run(mp, data, out, *args):
    mp.setattr(
        sys,
        "argv",
        [
            "train",
            "--device",
            "cpu",
            "--tiny",
            "--max-steps",
            "4",
            "--seq-len",
            "16",
            "--global-batch-tokens",
            "64",
            "--micro-batch",
            "2",
            "--eval-batches",
            "1",
            "--data",
            str(data),
            "--out",
            str(out),
            *map(str, args),
        ],
    )
    train.main()
    return [
        json.loads(line) for line in (out / "metrics.jsonl").read_text().splitlines()
    ]


def test_resume(data, tmp_path, monkeypatch):
    full, part = tmp_path / "full", tmp_path / "part"
    expected = run(monkeypatch, data, full)
    run(monkeypatch, data, part, "--stop-after", 2)
    actual = run(monkeypatch, data, part, "--resume", part / "latest.pt")
    for key in ["step", "cursor", "tokens_seen", "loss", "lr", "grad_norm"]:
        assert [r[key] for r in expected] == [r[key] for r in actual]

    def load(path):
        return torch.load(path / "latest.pt", weights_only=False)

    a, b = load(full), load(part)
    assert a["cursor"] == b["cursor"] == 16
    assert all(torch.equal(v, b["model"][k]) for k, v in a["model"].items())


def test_pipeline(data, tmp_path, monkeypatch, capsys):
    assert np.fromfile(data / "train.bin", dtype="<u2").size == 20000
    sources = json.loads((data / "manifest.json").read_text())["sources"]
    assert [s["train_tokens"] for s in sources.values()] == [18000, 1400, 600]
    row = run(monkeypatch, data, tmp_path, "--stop-after", 1)[0]
    for name in prepare_data.SOURCES:
        v = row["val"][name]
        assert np.isfinite(v["ppl"]) and v["loop2_ce"] == v["ce"]
    capsys.readouterr()
    monkeypatch.setattr(
        sys,
        "argv",
        ["generate", str(tmp_path / "latest.pt"), "--data", str(data), "--tokens", "2"],
    )
    generate.main()
    assert capsys.readouterr().out.startswith("What is truth?")


def test_clean():
    prose = "Here begins a long philosophical argument. " * 4
    raw = (
        "noise\n*** START OF THE PROJECT GUTENBERG EBOOK SAMPLE ***\n"
        "Contents\nTitle .... 3\nAnother .... 5\n\n"
        + prose
        + "\n*** END OF THE PROJECT GUTENBERG EBOOK SAMPLE ***\nnoise"
    )
    assert prepare_data.clean(raw) == prose.strip()


def test_groups(data):
    sources = json.loads((data / "manifest.json").read_text())["sources"]
    train_ids, val_ids = [
        set().union(*(s["group_hashes"][i] for s in sources.values())) for i in [0, 1]
    ]
    assert train_ids and val_ids and train_ids.isdisjoint(val_ids)
