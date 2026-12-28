"""Run from the project root after the three data50 training jobs."""
import json
import statistics
import subprocess
import sys
from pathlib import Path


def summarize(rows):
    end = rows[-1]
    assert [r["step"] for r in rows] == list(range(1, 1527))
    assert end["tokens_seen"] == 1526 * 32768
    splits = {}
    for name, final in end["val"].items():
        best = min((r for r in rows if "val" in r), key=lambda r: r["val"][name]["ce"])
        splits[name] = dict(final=final, best_step=best["step"], best=best["val"][name])
    grads = [r["grad_norm"] for r in rows if r["grad_norm"] is not None]
    return dict(
        val=splits, seconds=end["elapsed_sec"], gpu_hours=end["gpu_hours"],
        tokens=end["tokens_seen"], throughput=end["tokens_seen"]/end["elapsed_sec"],
        peak_gib=max(r["peak_vram_gib"] for r in rows),
        nonfinite=[r["step"] for r in rows if r["nonfinite"]],
        skip_rate=end["skip_rate"], grad_median_first_last_peak=[
            statistics.median(grads[:100]), statistics.median(grads[-100:]), max(grads)]
    )


def main():
    report = {}
    for name in ("A", "B2", "A-small"):
        path = Path("runs") / (name + "-50M")
        assert (path / "latest.pt").is_file()
        result = summarize([json.loads(s) for s in (path/"metrics.jsonl").read_text().splitlines()])
        result["example"] = subprocess.check_output(
            [sys.executable, "-m", "scripts.generate", str(path/"latest.pt"),
             "--data", "data50", "--tokens", "24"], text=True).strip()
        report[name] = result
        print(name, *(round(result[k], 5) for k in ("throughput","seconds","gpu_hours","peak_gib","skip_rate")),
              result["nonfinite"], [round(x,4) for x in result["grad_median_first_last_peak"]])
        for key, pair in result["val"].items():
            print(key, *[round(pair[p][k],5) for p in ("final","best") for k in ("ce","ppl")], pair["best_step"])
            if name=="B2":
                for i in (1,2):
                    print(i, *[round(pair["final"][f"loop{i}_{k}"],5) for k in ("ce","l2","cos")])
        print(repr(result["example"]))
    Path("runs/report50.json").write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
