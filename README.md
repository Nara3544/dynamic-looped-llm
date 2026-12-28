# Dynamic Recursive Depth in Parameter-Shared Transformers

**When does another pass help, and when does skipping it actually save time?** This project studies how to choose the number of passes through a shared transformer block for each token. We test the choice by moving useful operations, comparing simple stopping rules and accounting for key-value (KV) cache updates.

| Experiment | Finding | What limits the claim |
| --- | --- | --- |
| [26.5M language models](phase1/curve.csv) | At 150M tokens the looped model first led on all three validation splits. | One seed. Training to 200M took about 1.45× as long as dense training. |
| [ReZero finishing](phase1_rezero/REPORT.md) | Branch C passed all four criteria at matched estimated training FLOPs. | At +100M tokens it failed one classical philosophy comparison. |
| [Gate distillation](phase1_distill_gate/REPORT.md) | A 33,409-parameter MLP stayed within both CE limits. | It beat both controls in 7 of 9 conditions. The full test required 9 of 9. |
| [Synthetic state-reset](phase23_state_reset/step_c/REPORT.md) | Removing two irrelevant operations gave 14.746% for the old router and 99.577% for the new one at dependency depth 4. | An end-aligned schedule reached 99.772% at the new router's budget. |
| [Content-depth](phase23_content_depth/REPORT.md) | With length and reset position fixed, mean K rose with the number of active instructions in all three seeds. | Accuracy was 99.44% vs 99.54% for a [firing-count rule](phase23_content_depth/firing_control/REPORT.md) at the same total updates. |
| [Post-Halt KV](#what-the-cache-benchmark-measures) | One extra KV projection after stopping preserved 98.02% accuracy on synthetic depth 5. | This quality test used a trained synthetic model. |
| [RTX 4060 Ti decoding](#gate-cost-at-265m-parameters) | At batch 1 and K≈1.30 the small gate reached **1.274× / 1.260×** vs fixed K=2 at lengths 128 / 512. | Random weights. The trained gate's quality was evaluated at K≈1.60–1.98 only. |

## Run the tests

Use Python 3.11 in a virtual environment. From a shell with Git installed, run

```sh
git clone https://github.com/Nara3544/dynamic-looped-llm
cd dynamic-looped-llm
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q -rs
```

This source release includes model code, training scripts, tests, reports and per-seed metrics. Checkpoints, training corpora, prediction arrays and raw logs are excluded. Tests that need those artifacts or Apple MPS report a skip when unavailable. The [research notes](KNOWLEDGE.md) and [literature review](literature/dynamic_looped_papers.md) are in Japanese.

To check the Day 6–7 comparisons from the published JSON, run `python -m pytest -q tests/test_gate_results.py phase1_distill_gate/test_distill.py::test_saved phase23_content_depth -rs`. This rechecks the LM decisions, the synthetic validation selections and the per-seed allocation of updates. Replaying individual predictions requires regenerated artifacts. The LM scripts check hashes against the original runs and require the corresponding data and checkpoints.

## Check the synthetic results

From the repository root, use the Python standard library to average the per-seed counts in the [Step C results](phase23_state_reset/step_c/results.json). Accuracy uses the specified depth subset. Mean K always covers the whole split.

```sh
python - <<'PY'
import json
from pathlib import Path
from statistics import mean

runs = json.loads(Path("phase23_state_reset/step_c/results.json").read_text())["runs"]
for split, depth, methods in [
    ("test", "all", ["variable"]),
    ("short2", "4", ["step_b", "variable", "variable_aligned"]),
    ("ood5", "5", ["variable", "fixed4"]),
]:
    for method in methods:
        rows = [run["metrics"][split][method] for run in runs]
        acc = mean(100 * r[depth]["correct"] / r[depth]["n"] for r in rows)
        k = mean(r["all"]["mean_k"] for r in rows)
        print(split, method, f"accuracy={acc:.3f}%", f"whole-split K={k:.4f}")
PY
```

The [Step C tests](phase23_state_reset/step_c/test_step_c.py) also check the [locked validation choices](phase23_state_reset/step_c/locked.json). To regenerate weights and predictions, follow the reports in order for [Step A](phase23_state_reset/REPORT.md), [Step B](phase23_state_reset/step_b/REPORT.md) and [Step C](phase23_state_reset/step_c/REPORT.md). The original training runs used Apple MPS. Work in a separate checkout because training replaces saved results. After regeneration, run `python replay.py --device cpu` inside `phase23_state_reset/step_c` to compare predictions and per-token pass counts for the first 256 examples of each split.

## What the router learned

A `SET` overwrites the current state. Only the operations after the final `SET` determine the answer. Their count is **d**. **K** counts shared-block updates per token, excluding the final readout. Removing two operations before the last reset moves the useful suffix without changing its content, depth or answer.

Step B used position-specific supervision. Step C freezes the backbone and gives the [gate](phase23_state_reset/step_c/local_gate.py) only the current hidden state. Its loss combines final-answer cross-entropy and a uniform penalty on mean K. The hidden state can still encode position.

| Variable-length Step C, three seeds on Apple M5 | Accuracy, mean ± sample SD | Whole-split mean K |
| --- | ---: | ---: |
| Standard, all depths | 99.886 ± 0.136% | 1.5950 |
| Two operations removed, d=4 subset | 99.577 ± 0.489% | 1.4747 |
| Unseen d=5 | 98.031 ± 1.568% | 1.9616 |

The original tokenized splits had 0.0% exact input overlap. The shortened test retains paired rows, including repeated inputs after shortening. Its d=4 subset has 2,048 examples per seed. The headline Step B figure uses the same Step C evaluation. The earlier project summary recorded 14.86% separately.

The router passed the standard-test K criterion and failed the stricter 1.80 cap across all sets. A separate audit found 94.75% agreement with a distance-from-reset rule.

### Holding reset distance constant

In [content-depth](phase23_content_depth/REPORT.md), each six-token input starts with a mode and state, followed by four conditional instructions and a query. Only instructions matching the mode change the state. For one through four changes, mean K rose from **1.333 to 1.828, 2.474 and 2.954**. Flipping only the mode from one to three active instructions increased updates for all 2,048 pairs in each seed.

**Both strict tests failed.** At depth four, no seed beat every matched control by the required five percentage points. In the [follow-up](phase23_content_depth/firing_control/REPORT.md), a rule based on cumulative firings matched the router's total updates exactly within each seed (mean K 2.14760). Accuracy averaged **99.443% for the router and 99.540% for the rule**. The paired difference was −0.098 percentage points (95% bootstrap interval −0.199 to +0.004, conditional on these three seeds). Only seed 42 had a positive lower bound. The router responded to content, but this task does not establish a general ability to estimate difficulty.

## Language modeling and domain retention

The [training comparison](scripts/phase1.py) pairs a six-layer dense model (`A-small`) with `B2_plus`, which has one input layer, four shared layers run twice and one output layer. Both have about 26.5M parameters. General text measures language modeling. Modern and classical philosophy are downstream domain checks.

| Tokens | General | Modern philosophy | Classical philosophy |
| --- | ---: | ---: | ---: |
| 50M | +0.0350 | +0.0363 | +0.0275 |
| 100M | +0.0103 | +0.0054 | −0.0041 |
| 150M | −0.0039 | −0.0052 | −0.0035 |
| 200M | −0.0037 | −0.0071 | −0.0080 |

Cells show cross-entropy in nats for `B2_plus` minus `A-small` on the original 8,192-token evaluation windows. Negative values favor the looped model. [Unrounded curve](phase1/curve.csv) · [Model code](src/model.py)

The [finishing study](phase1_finishing/REPORT.md) continued the same 200M looped checkpoint for another 100M general-text tokens on two T4s, using seed 42. Sampling K from 1 through 4 per update lowered full-validation loss at K=1 by 0.223–0.246 nats against the fixed continuation evaluated at K=1. Fixed K=2 won every split at equal tokens and equal estimated training FLOPs. The sampled model degraded from K=3 to K=4. Modern philosophy loss increased relative to the parent in both comparisons, consistent with forgetting. The [full-validation metrics](phase1_finishing/results.json) use longer evaluation files than the curve above.

### Day 6–7 · Early exit at 26.5M parameters

All three studies used seed 42 and 182,092 validation targets across general text, modern philosophy and classical philosophy, in that order. A is the fixed K=2 continuation of the looped model. B samples K=1–4. C uses B's schedule and initializes the residual coefficients for passes 3 and 4 to zero. Lower cross-entropy (CE, nats) is better.

| Study | Result | Verdict |
| --- | --- | --- |
| [Frozen B](phase1_lm_gate/REPORT.md) | First-pass confidence (top-two logit gap) beat the Ouro-style gate, position schedule and shuffle in all 3 budgets × 3 splits. At K≈1.98 the gaps to A were +0.02219 / +0.02540 / +0.01932. | **FAIL** on the +0.020 limit in two splits. |
| [ReZero C, matched estimated training FLOPs](phase1_rezero/REPORT.md) | C used 82,968,576 additional tokens and A used 96,075,776. At K≈1.98 the gaps to A were +0.016977 / +0.017620 / +0.015097. | **PASS** on all four criteria. |
| [ReZero C, +100M tokens](phase1_rezero/results.json) | The sole miss was classical philosophy at K≈1.60, **+0.000227** vs shuffle with identical stop counts. | **FAIL** overall. |
| [C, entropy self-distillation](phase1_distill_gate/REPORT.md) | At +100M the MLP's largest gap to its teacher was +0.004230 across nine conditions (limit +0.005). At K≈1.98 its largest gap to A was +0.015423 (limit +0.020). | Both CE limits **PASS**. Overall **FAIL** with 7/9 wins against both controls. |

The four ReZero criteria bound C2 − A2 at +0.015, C4 − C3 at +0.005 and confidence at K≈1.98 minus A2 at +0.020 on every split. The fourth requires lower CE than both controls in every cell. The distilled gate scores the first-pass hidden state once without a vocabulary projection for routing. It missed the position control on classical philosophy at K≈1.60 and 1.80, and shuffle at 1.60. The budgets are logical pass counts. Full validation used masked computation.

## What the cache benchmark measures

**Post-Halt 1x Reproject KV** computes next-pass keys and values from the token's final hidden state once, then reuses them for later passes. In a sequential synthetic d=5 test it scored 98.02%. Direct substitutions into the same setup scored 17.99% for active-only KV, 12.77% for first-pass sharing and 19.47% for deepest-available KV. These are transfer tests on this model. They do not measure the original systems trained with their own cache policies.

On the [four shared LM layers](phase1_lm_gate/REPORT.md), a mixed K=1,2,3 schedule gave a maximum FP32 logit difference of 1.53×10⁻⁵ and a CE difference of 4.8×10⁻⁷ vs recomputing masked KV each pass (256 tokens). With FP16 autocast the CE difference was 1.48×10⁻⁵ (1,024 tokens). These short calibration checks met the numerical tolerances.

### Gate cost at 26.5M parameters

The RTX 4060 Ti 8 GB BF16 comparison used **random weights and teacher forcing**. A ratio above 1 means faster decoding than fixed K=2. The confidence gate ran the final layer and LM head to make its decision and lost to fixed K=2 in 14 of 16 conditions.

| Batch 1, small gate | Length 128 | Length 512 |
| --- | ---: | ---: |
| K≈1.30, decode | 1.274× | 1.260× |
| K≈1.30, throughput including prefill | 1.146× | 1.203× |
| K≈1.60, decode | 0.940× | 1.045× |

At batch 4 fixed K=2 was fastest throughout. The K≈1.30 speed result has no corresponding trained quality measurement. A joint quality and timing test on the same trained weights remains open.

### Earlier live-router sweep on RTX 4060 Ti

This separate benchmark timed the **live router**, gathering active tokens, restoring their outputs, Post-Halt 1x Reproject KV, cache updates and vocabulary projection. Speedups compare median decode times at the same model size and sequence length.

- **Batch 1** ran **1.92–2.46×** faster than fixed K=4 and **1.09–1.26×** faster than fixed K=2 across all 18 combinations of model size (26.5M, 134M, 494M), sequence length (128, 512) and target mean K (1.3, 1.6, 2.0).
- **Batch 4** reached **1.59–2.43×** over fixed K=4 across the six conditions with target mean K=1.3. Gathering and restoring tokens reduced the advantage at higher K.

Across both batch sizes, 24 of 36 configurations reached at least 1.20× over fixed K=4. No WDDM spill was observed. Shared GPU memory rose by at most 2 MiB.

These are **teacher-forced timings with random weights**. They do not establish a speedup at matched language quality. The [benchmark summary](KNOWLEDGE.md) is included. The Windows engine and raw timing logs are outside this release.

An earlier benchmark used preset stopping depths and omitted routing and active-token gathering. Across its separate grid of 24 conditions, Post-Halt KV averaged 1.713× over fixed K=4 and masking alone averaged 0.979×.

## Planned scale study

We plan three seeds each at 134M and 500M parameters, comparing dense, fixed looped and variable-depth finishing with ReZero and a causal router. We will compare equal-token and equal-training-FLOP checkpoints separately, and measure quality alongside live decoding latency. Planned releases include code, logs, reproduction scripts and a technical report on GitHub, plus weights and redistributable evaluation sets on Hugging Face.
