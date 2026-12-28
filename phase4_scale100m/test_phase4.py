import json
import random
from collections import Counter

import numpy as np
import pytest
import torch
from tokenizers import Tokenizer

from model_100m import Config, DenseLM, LoopedLM
from phil_eval.eval_philosophy import TASKS, predict, read, score
from phil_eval.holdout import BENCH, Holdout
from phil_eval.prepare_sft import process
from prepare_shards_1b import build
from train_section import batch, parse, restore, run, wsd_schedule

torch.set_num_threads(2)
SMALL = Config(32, 4, 2, 64, 300)


def test_actual_100m():
    model = LoopedLM(grad_checkpoint=True)
    assert sum(p.numel() for p in model.parameters()) == 100748419
    x = torch.randint(0, 16384, (1, 7))
    loss = model(x, x.roll(-1, 1), k=2)
    loss.backward()
    assert loss.isfinite() and model.blocks[1].qkv.weight.grad.norm() > 0
    assert model.inject.weight.grad.norm() > 0


def test_rezero_and_gradients():
    m = LoopedLM(SMALL, True)
    ids = torch.randint(0, 300, (2, 12))
    assert torch.equal(m(ids, k=2), m(ids, k=4))
    m(ids, ids, k=4).backward()
    assert torch.all(m.alpha.grad.abs() > 0)
    m.zero_grad()
    m.gate.requires_grad_(True)
    m.distill_loss(ids).backward()
    assert m.embed.weight.grad is None and m.gate[1].weight.grad.norm() > 0


def test_no_future_leak():
    m = LoopedLM(SMALL).eval()
    with torch.no_grad():
        m.alpha.fill_(0.35)
        a = torch.randint(0, 300, (2, 20))
        b = a.clone()
        b[:, 9:] = (a[:, 9:] + 1) % 300
        for k in range(1, 5):
            assert torch.equal(m(a, k=k)[:, :9], m(b, k=k)[:, :9])
        for t in (-100.0, 0.0, 100.0):
            assert torch.equal(m.gated(a, t)[0][:, :9], m.gated(b, t)[0][:, :9])


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    root = tmp_path_factory.mktemp("source")
    for name in ["general", "modern_phil", "classic_phil"]:
        with (root / (name + ".jsonl")).open("w") as f:
            for j in range(30):
                print(
                    json.dumps(
                        {
                            "text": (
                                f"{name} Philosophy and knowledge in text number {j} can be discussed here. "
                                * 10
                            )
                        }
                    ),
                    file=f,
                )
    out = root / "data"
    meta = build(root, out, 400, 200, 16, vocab=300)
    assert meta["per_window"] == {"general": 190, "modern_phil": 7, "classic_phil": 3}
    assert len({s["sha256"] for s in meta["shards"]}) == 5
    assert meta == build(root, root / "repeat", 400, 200, 16, vocab=300)
    return out


def launch(data, out, *args):
    return run(
        parse(
            [
                "--tiny",
                "--cpu",
                "--data",
                str(data),
                "--seq",
                "8",
                "--micro",
                "2",
                "--batch-tokens",
                "128",
                "--out",
                str(out),
                "--deterministic",
                *map(str, args),
            ]
        )
    )


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def identical(a, b):
    assert type(a) is type(b)
    if isinstance(a, torch.Tensor):
        assert torch.equal(a, b)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for k in a:
            identical(a[k], b[k])
    elif isinstance(a, (tuple, list)):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            identical(x, y)
    else:
        assert a == b


def test_batch_tail():
    data = np.arange(1, 15)
    x, y = batch(data, 0, 14, 16, 8, "cpu")
    assert y.flatten().tolist() == [*data, -100, -100]
    assert x.flatten().tolist() == [0, *data, 0]
    assert batch(data, 20, 0, 16, 8, "cpu")[1].eq(-100).all()


def test_relay(data, tmp_path):
    def train(name, *args):
        launch(data, tmp_path / name, *args)
        return tmp_path / name / "latest.pt"

    whole = train("whole")
    partial = train("partial", "--max-updates", 2)
    with pytest.raises(ValueError, match="incomplete"):
        train("bad", "--resume", partial, "--section", 2)
    resumed = train("resume", "--resume", partial)
    identical(load(whole), load(resumed))
    rng = load(whole)["rng"][0]

    def sample():
        restore(rng, torch.device("cpu"))
        return [random.random(), np.random.rand(), torch.rand(4)]

    identical(sample(), sample())
    one = train("next", "--section", 2, "--resume", whole)
    two = train("next2", "--section", 2, "--resume", resumed)
    identical(load(one), load(two))
    for i in [3, 4]:
        one = train(str(i), "--section", i, "--resume", one)
    for branch in ["fixed", "dynamic"]:
        args = ["--section", 5, "--branch", branch]
        head = train(branch, *args, "--resume", one)
        sub = train("sub" + branch, *args, "--resume", one, "--max-updates", 1)
        again = train("again" + branch, *args, "--resume", sub)
        identical(load(head), load(again))
        assert load(head)["metrics"]["tokens"] == 1800
        tail = train(
            branch + "b", "--section", "5b", "--branch", branch, "--resume", head
        )
        assert load(tail)["metrics"]["tokens"] == 2000
    with pytest.raises(ValueError, match="Branch"):
        train("badbranch", "--section", "5b", "--resume", head)
    sample_preds = list(
        predict(read(BENCH)[:1], tail, data / "tokenizer.json", "cpu", 2, 1)
    )
    assert sample_preds[0]["choice"] in range(3)


def test_benchmark(data, tmp_path):
    result = launch(data, tmp_path / "bench", "--benchmark", 1)
    assert result["tokens_per_sec"] > 0 and not (tmp_path / "bench").exists()


def test_benchmark_structure():
    items = read(BENCH)
    assert (
        len(items)
        == len({q["id"] for q in items})
        == len({q["scenario"] for q in items})
        == 64
    )
    assert {q["task"] for q in items} == set(TASKS)
    cells = Counter((q["domain"], q["task"]) for q in items)
    assert len(cells) == 32 and set(cells.values()) == {2}
    guard = Holdout()
    for q in items:
        assert len(set(q["options"])) == 3 and q["answer"] in range(3)
        assert len(q["rubric"]) == 2 and guard.overlaps(q["scenario"].upper())
    pred = [
        {"id": q["id"], "choice": q["answer"], "rationale": "Explained here"}
        for q in items
    ]
    marks = [
        {"id": q["id"], "criterion_1": 2, "criterion_2": 2, "coherence": 1}
        for q in items
    ]
    assert score(items, pred, marks)["overall"] == {
        "n": 64,
        "accuracy": 1.0,
        "rubric_6": 5.0,
        "joint_pass": 1.0,
    }
    with pytest.raises(ValueError):
        score(items, pred[1:])


def test_sft(tmp_path, data):
    sample = {
        "source": "author",
        "license": "CC0-1.0",
        "language": "en",
        "prompt": "How can a community justify using lotteries to allocate scarce resources?",
        "response": "A lottery gives every applicant the same chance of receiving a place. That feature matters when no morally relevant difference distinguishes equally urgent claims.",
    }
    path = tmp_path / "source.jsonl"
    path.write_text(
        "\n".join(
            map(
                json.dumps,
                [
                    sample,
                    sample,
                    dict(sample, response="bad"),
                    dict(sample, prompt=read(BENCH)[0]["scenario"]),
                    dict(sample, license="unknown"),
                ],
            )
        )
    )
    out = tmp_path / "sft"
    stats = process([path], out, Tokenizer.from_file(str(data / "tokenizer.json")))
    assert (
        stats["duplicate_prompt"]
        == stats["quality"]
        == stats["holdout"]
        == stats["provenance_or_language"]
        == 1
    )
    (row,) = read(out / "train.jsonl") + read(out / "validation.jsonl")
    assert row["labels"][0] == -100 and row["labels"][-1] == 0


def test_private_kernels(tmp_path):
    import runpy
    from pathlib import Path

    mod = runpy.run_path(str(Path(__file__).parent / "kaggle/pack.py"))
    for stage in mod["STAGES"]:
        mod["pack"](tmp_path, "owner", "owner/shards", stage)
        meta = json.loads((tmp_path / stage / "kernel-metadata.json").read_text())
        assert meta["is_private"] and not meta["enable_internet"]
        if stage.startswith("s5-"):
            assert meta["kernel_sources"] == ["owner/phase4-s4"]
        compile((tmp_path / stage / "relay.py").read_text(), "relay.py", "exec")


def test_open_import(tmp_path):
    from collect_philosophy import articles
    from phil_eval.import_stack import extract

    p = tmp_path / "Posts.xml"
    p.write_text("""<posts>
    <row Id="2" PostTypeId="2" Score="4" OwnerUserId="11" ContentLicense="CC BY-SA 4.0" Body="&lt;p&gt;Argument&lt;/p&gt;"/>
    <row Id="1" AcceptedAnswerId="2" PostTypeId="1" Score="2" OwnerUserId="10" ContentLicense="CC BY-SA 4.0" Body="Question" Title="Topic"/>
    </posts>""")
    (pair,) = extract(p)
    assert pair["response"] == "Argument" and len(pair["attribution"]) == 2
    selected = list(
        articles(
            [
                {"text": "Epistemology and philosophy of mind. " * 50},
                {"text": "Winter sports " * 60},
            ]
        )
    )
    assert len(selected) == 1


def test_checkpoint_guard(data, tmp_path):
    launch(data, tmp_path / "seed", "--max-updates", 1)
    ck = tmp_path / "seed/latest.pt"
    with pytest.raises(ValueError, match="Incompatible"):
        launch(data, tmp_path / "bad", "--resume", ck, "--lr", "0.04")
    with pytest.raises(ValueError, match="gap"):
        launch(data, tmp_path / "bad", "--resume", ck, "--section", "4")


def test_validation(data, tmp_path):
    from validate_lm import validate

    launch(data, tmp_path / "seed", "--max-updates", 1)
    rows = validate(tmp_path / "seed/latest.pt", data, depths=(2, 4))
    assert len(rows) == 6 and all(r["ppl"] > 1 for r in rows)
    for a, b in zip(rows[::2], rows[1::2]):
        assert a["ce"] == b["ce"] and a["n"] == 20


def test_dense_size_and_execution():
    with torch.device("meta"):
        looped, dense = LoopedLM(), DenseLM()

    def count(model):
        return sum(p.numel() for p in model.parameters())

    assert count(dense) == 100_742_144
    assert abs(count(dense) / count(looped) - 1) < 0.001
    model = DenseLM(SMALL)
    calls = []
    for block in model.blocks:
        block.register_forward_hook(lambda m, args, out: calls.append(m))
    ids = torch.randint(0, 300, (2, 8))
    model(ids, ids).backward()
    assert calls == list(model.blocks) and len(set(calls)) == 6
    assert all(p.grad is not None for p in model.parameters())
    with pytest.raises(ValueError, match="one pass"):
        model(ids, k=2)


def test_wsd_curve():
    def lr(tokens):
        return wsd_schedule(tokens, 1_000_000, 40_000_000, 1_600_000_000, 2_000_000_000)

    assert lr(0) == 0.025 and lr(19_000_000) == 0.5
    assert lr(40_000_000) == lr(1_600_000_000) == 1
    assert lr(1_800_000_000) == pytest.approx(0.55)
    assert lr(1_900_000_000) < lr(1_800_000_000)
    assert lr(2_000_000_000) == lr(3_000_000_000) == 0.1
    with pytest.raises(SystemExit):
        parse(["--data", ".", "--lr-schedule", "wsd", "--decay-end-tokens", "20"])


@pytest.mark.parametrize("variant", ["looped", "dense"])
def test_wsd_resume_and_extension(data, tmp_path, variant):
    def train(name, start, end, *args):
        launch(
            data,
            tmp_path / name,
            "--variant",
            variant,
            "--lr-schedule",
            "wsd",
            "--warmup-tokens",
            128,
            "--decay-start-tokens",
            start,
            "--decay-end-tokens",
            end,
            *args,
        )
        return tmp_path / name / "latest.pt"

    whole = train("whole", 256, 400)
    stable = train("stable", 128, 256, "--max-updates", 1)
    extended = train("extended", 256, 400, "--resume", stable, "--max-updates", 2)
    assert load(extended)["optimizer"]["param_groups"][0]["lr"] == pytest.approx(
        3e-4 * wsd_schedule(384, 128, 128, 256, 400)
    )
    resumed = train("resumed", 256, 400, "--resume", extended)
    identical(load(whole), load(resumed))
    assert load(whole)["optimizer"]["param_groups"][0]["lr"] == pytest.approx(3e-5)
    with pytest.raises(ValueError, match="Incompatible"):
        train("past_decay", 512, 800, "--resume", extended)
    with pytest.raises(ValueError, match="Incompatible"):
        launch(data, tmp_path / "wrong", "--variant", variant, "--resume", stable)
    if variant == "dense":
        from validate_lm import validate

        assert load(whole)["metrics"]["k_hist"] == [4, 0, 0, 0]
        assert [row["k"] for row in validate(whole, data)] == [1, 1, 1]
        assert (
            len(
                list(
                    predict(
                        read(BENCH)[:1], whole, data / "tokenizer.json", "cpu", 2, 1
                    )
                )
            )
            == 1
        )
        with pytest.raises(SystemExit):
            parse(["--data", ".", "--variant", "dense", "--branch", "dynamic"])


@pytest.mark.parametrize("variant", ["looped", "dense"])
def test_compile_roundtrip(data, tmp_path, monkeypatch, variant):
    # Real Dynamo graphs, without requiring a platform-specific native compiler.
    compile_model = torch.compile
    graphs = []

    def backend(graph, inputs):
        graphs.append(graph)
        return graph.forward

    monkeypatch.setattr(
        torch,
        "compile",
        lambda model: compile_model(model, backend=backend, fullgraph=True),
    )

    def train(name, *args):
        launch(data, tmp_path / name, "--variant", variant, *args)
        return tmp_path / name / "latest.pt"

    whole = train("whole")
    eager = train("eager", "--max-updates", 1)
    compiled = train("compiled", "--compile", "--resume", eager, "--max-updates", 2)
    assert graphs
    assert load(compiled)["model"].keys() == load(eager)["model"].keys()
    resumed = train("back", "--resume", compiled)
    identical(load(whole), load(resumed))


def test_extended_relay_and_mix(data, tmp_path):
    root = tmp_path / "larger"
    meta = build(
        data.parent,
        root,
        400,
        200,
        16,
        vocab=300,
        num_shards=10,
        finish_modern_pct=10,
        finish_classic_pct=5,
    )
    assert meta["branch_after"] == 8 and meta["finish_from"] == 9
    for i, shard in enumerate(meta["shards"]):
        assert shard["per_window"] == (
            {"general": 190, "modern_phil": 7, "classic_phil": 3}
            if i < 8
            else {"general": 170, "modern_phil": 20, "classic_phil": 10}
        )
    assert meta["sources"]["modern_phil"]["pool_tokens"] == 8 * 14 + 2 * 40
    assert meta["sources"]["classic_phil"]["pool_tokens"] == 8 * 6 + 2 * 20
    with pytest.raises(ValueError, match="percentages"):
        build(data.parent, tmp_path / "invalid", finish_modern_pct=99)
    with pytest.raises(ValueError, match="before"):
        launch(root, tmp_path / "early", "--section", 8, "--branch", "dynamic")

    def train(section, branch="fixed", previous=None):
        out = tmp_path / f"{branch}{section}"
        args = ("--resume", previous) if previous else ()
        launch(
            root,
            out,
            "--section",
            section,
            "--branch",
            branch,
            "--lr-schedule",
            "wsd",
            "--warmup-tokens",
            256,
            "--decay-start-tokens",
            3200,
            "--decay-end-tokens",
            4000,
            *args,
        )
        return out / "latest.pt"

    ck = None
    for section in range(1, 9):
        ck = train(section, previous=ck)
    assert load(ck)["metrics"]["tokens"] == 3200
    assert load(ck)["scheduler"]["_last_lr"][0] == 3e-4
    for branch in ("fixed", "dynamic"):
        fork = train(9, branch, ck)
        assert load(fork)["scheduler"]["_last_lr"][0] == pytest.approx(0.55 * 3e-4)
        assert load(train(10, branch, fork))["metrics"]["tokens"] == 4000
    with pytest.raises(ValueError, match="Branch"):
        train(10, "fixed", fork)


def test_legacy_checkpoint_and_variant_guard(data, tmp_path):
    launch(data, tmp_path / "whole")
    launch(data, tmp_path / "start", "--max-updates", 2)
    path = tmp_path / "start/latest.pt"
    legacy = load(path)
    del legacy["signature"]["variant"], legacy["signature"]["lr_schedule"]
    torch.save(legacy, path)
    launch(data, tmp_path / "resumed", "--resume", path)
    identical(load(tmp_path / "whole/latest.pt"), load(tmp_path / "resumed/latest.pt"))
    with pytest.raises(ValueError, match="Incompatible"):
        launch(data, tmp_path / "bad", "--variant", "dense", "--resume", path)


def test_replay_cap_includes_finishing(data, tmp_path):
    # Leave a validation document and one very short training document.
    for name in ("general", "modern_phil", "classic_phil"):
        filename = name + ".jsonl"
        lines = (data.parent / filename).read_text().splitlines()
        if name == "modern_phil":
            lines = [lines[0], json.dumps({"text": "Philosophy " * 16})]
        (tmp_path / filename).write_text("\n".join(lines))
    with pytest.raises(ValueError, match="modern_phil.*replay cap"):
        build(
            tmp_path,
            tmp_path / "capped",
            400,
            200,
            16,
            vocab=300,
            path=data / "tokenizer.json",
            max_passes=1,
            modern_pct=0,
            finish_from=4,
            finish_modern_pct=75,
        )
