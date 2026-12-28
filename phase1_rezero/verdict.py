"""Pass/fail and recovery checks. Only the standard library is needed locally."""

import math
import hashlib, random

DOMAINS = {"general": 131071, "modern_phil": 30977, "classic_phil": 20044}
BUDGETS = {"1.60": (282, 20, 5), "1.80": (385, 20, 5), "1.98": (477, 20, 5)}


def verdict(obj, strict=False):
    a = obj["A"]["rows"]["2"]
    c = obj["C"]["rows"]
    dynamic = obj["C"]["strict"] if strict else c

    def diff(x, y):
        return {s: x[s]["ce"] - y[s]["ce"] for s in DOMAINS}

    def threshold(x, y, lim):
        delta = diff(x, y)
        return dict(delta=delta, limit=lim, passed=max(delta.values()) <= lim)

    tests = {
        "1": threshold(c["2"], a, 0.015),
        "2": threshold(c["4"], c["3"], 0.005),
        "3": threshold(dynamic["margin_1.98"], a, 0.020),
    }
    by_budget = {}
    for q in BUDGETS:
        route = dynamic["margin_" + q]
        controls = {
            k: diff(route, dynamic[k + "_" + q]) for k in ("position", "shuffle")
        }
        by_budget[q] = dict(
            delta=controls,
            passed=all(max(row.values()) < 0 for row in controls.values()),
        )
    tests["4"] = dict(
        budgets=by_budget, passed=all(x["passed"] for x in by_budget.values())
    )
    return dict(tests=tests, passed=all(t["passed"] for t in tests.values()))


def validate(result):
    tr = result["training"]
    assert tr["matched_B_steps"] == 3052 and tr["seed"] == 42 and tr["peak_lr"] == 1e-4
    assert (
        tr["k_sha"]
        == hashlib.sha256(
            bytes(random.Random(42 + i).randint(1, 4) for i in range(1, 3053))
        ).hexdigest()
    )
    assert tr["initial"] == dict(max_logit_errors=[0.0] * 4, extra_hidden_identity=True)
    assert (
        tr["data"]["parent_sha"]
        == "47365f001e75f50987200727813954140671da0446b1ec20565bed914fa23dcf"
    )
    assert {k: tuple(v) for k, v in result["budgets"].items()} == BUDGETS
    for point, nstep, ntok, flops in [
        ("iso", 2532, 82968576, 23724918306766848),
        ("final", 3052, 100000000, 28581374529110016),
    ]:
        v = tr[point]
        assert (v["step"], v["tokens"], v["flops"]) == (nstep, ntok, flops)
        obj = result[point]
        assert v["alpha"] == obj["C"]["audit"]["alpha"] and len(v["alpha"]) == 2
        assert all(math.isfinite(x) for x in v["alpha"])
        for s, n in DOMAINS.items():
            mov = obj["C"]["audit"]["movement"][s]
            assert len(mov) == 4
            for i, r in enumerate(mov, 1):
                assert (
                    r["n"] == n
                    and r["loop"] == i
                    and r["l2"] >= 0
                    and abs(r["cosine"]) <= 1.000001
                )
        for b in "ABC":
            src = obj[b]
            for q in BUDGETS:
                assert src["audit"]["prefix"][q] == dict(
                    prefix=256, decision_changes=0, max_logit_error=0, score_changes=0
                )
            expected = {
                k + "_" + q
                for k in (
                    ("margin", "position", "shuffle") if b == "C" else ("margin",)
                )
                for q in BUDGETS
            }
            assert set(src["rows"]) == expected | set("1234")
            if b == "C":
                assert set(src["strict"]) == expected
            for mode in ("rows", "strict") if b == "C" else ("rows",):
                for tag, row in src[mode].items():
                    assert set(row) == set(DOMAINS)
                    for s, r in row.items():
                        n = DOMAINS[s]
                        assert n == r["n"] == sum(r["counts"])
                        assert len(r["counts"]) == 4 and min(r["counts"]) >= 0
                        assert math.isclose(math.exp(r["ce"]), r["ppl"], rel_tol=1e-12)
                        assert (
                            r["mean_k"]
                            == sum(i * c for i, c in enumerate(r["counts"], 1)) / n
                        )
                        if tag.isdigit():
                            assert r["counts"][int(tag) - 1] == n
                        else:
                            q = tag.split("_")[1]
                            assert abs(r["mean_k"] - float(q)) < 0.01
                            if mode == "strict":
                                whole, t = divmod(n, 512)
                                lim = [
                                    i * whole + round(i * t / 512) for i in BUDGETS[q]
                                ]
                                assert [
                                    sum(r["counts"][i:]) for i in range(1, 4)
                                ] == lim
        assert (
            verdict(obj) == obj["verdict"]
            and verdict(obj, True) == obj["strict_verdict"]
        )
