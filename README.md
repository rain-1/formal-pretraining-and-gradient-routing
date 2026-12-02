# Certified counterfactual learning

Train paired character-level autoregressive language models on TinyStories, measure how a controlled training-data change affects continuation likelihood, and check a lower bound on the likelihood ratio in Lean 4.

The bundled matched-replacement run uses a 17,019-parameter embedding–MLP model. Its final checkpoints, lossless FP32 rational exports, certificate and Lean source are included. The theorem `Generated.SmokeMatched.target_0017_learned` compares the probability of `LWAFSR.` after `Code for Dequdr: ` in those exact exported models. The match uses the final 16 context tokens, then advances the window with each continuation token.

| Quantity | Matched baseline | Skyline |
| --- | ---: | ---: |
| Training tokens | 128,746 | 128,746 |
| Optimizer steps | 503 | 503 |
| General validation perplexity | 10.800 | 10.749 |
| Measured conditional log-likelihood | −55.974 bits | −14.447 bits |
| Exact mathematical probability bound | ≤ 1.923 × 10⁻¹⁷ | ≥ 4.205 × 10⁻⁵ |

The measured gain is **41.527 bits**. The Lean theorem establishes a gain of **at least 40 bits** for exact mathematical inference, equivalent to a likelihood ratio of at least 1,099,511,627,776. See [the research record](RESEARCH.md), [the theorem](formal/Generated/SmokeMatched.lean), and [the certificate](artifacts/smoke-matched/certification/final/lossless/target-0017.json).

## Check the supplied result

Install the Lean toolchain manager `elan` and Python 3.11 or newer. Lake selects the toolchain from [formal/lean-toolchain](formal/lean-toolchain) and pins Mathlib and its dependencies in [formal/lake-manifest.json](formal/lake-manifest.json).

```sh
cd formal
lake exe cache get
lake build Generated.SmokeMatched Tests.Checker Tests.SmokeMatched
```

The seed-42 proof took about three minutes to check on the experiment host. The build verifies the concrete exported weights and prints the ratio and log-gain theorems’ axioms. The proofs use `decide +kernel` for exact arithmetic. The Lean tests include false gain claims, mismatched model data and token bounds whose error is smaller than floating-point resolution. See [the verification log](artifacts/proofs/smoke-matched.log).

## Run a fresh experiment

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[test]'
python -m pytest -q

certified-lm train --config configs/smoke.toml --comparison matched --device cuda --run artifacts/reproduced-matched
certified-lm evaluate --run artifacts/reproduced-matched
certified-lm certify --run artifacts/reproduced-matched --document target-0017 --quantization-bits 12 --module ReproducedMatched
(cd formal && lake build Generated.ReproducedMatched Generated.ReproducedMatchedFixed12)
```

Use `--device cpu` for CPU training. Seed 42 initializes both models in the bundled pair, and `--seed` changes the initialization and example order while keeping the canaries fixed. Checkpoints produced on a different device or PyTorch build may differ. Each generated theorem checks the weights and bounds of its own run. The `train` command requires a fresh output directory. Each run saves the selected stories and source digests from the pinned dataset revision. [TinyStories data](https://huggingface.co/datasets/roneneldan/TinyStories/tree/f54c09fd23315a6f9c86f9dc80f725de7d8f9c64).

Use `--comparison addition` with a fresh directory to run the general-only baseline. Use `configs/tiny.toml` for a one-million-character corpus or `configs/primary.toml` for a five-million-character corpus and the larger MLP. The included experiments use the smoke configuration.

```sh
certified-lm generate --run artifacts/smoke-matched --prompt "Once upon a time"
certified-lm replay \
  artifacts/smoke-matched/certification/final/lossless/target-0017.json \
  artifacts/smoke-matched/certification/final/lossless/baseline.json \
  artifacts/smoke-matched/certification/final/lossless/skyline.json \
  --module SmokeMatched
certified-lm plot --run artifacts/smoke-matched \
  --verified-certificate artifacts/smoke-matched/certification/final/lossless/target-0017.json \
  --output artifacts/reports/smoke-matched
```

## Finite ensemble and fixed-point exports

The same target and token split were used for all three matched pairs. The roster includes seeds 42, 43 and 44. The ensemble proof checks the mean on these three model pairs.

| Seed | Measured gain | Lean lower bound |
| --- | ---: | ---: |
| 42 | 41.527 bits | 40 bits |
| 43 | 44.671 bits | 44 bits |
| 44 | 37.093 bits | 36 bits |
| Mean | 41.097 bits | 40 bits |

```sh
certified-lm ensemble --roster configs/ensemble.toml --output artifacts/ensemble
(cd formal && lake build Generated.SmokeEnsemble Generated.SmokeMatchedFixed12)
certified-lm plot-ensemble --verified-report artifacts/ensemble/ensemble.json \
  --output artifacts/reports/ensemble-gain.png
```

The aggregation command requires a certificate from every seed in its roster, including seeds with signed negative bounds. For new seeds, train, evaluate and certify each run using the same `--document` before aggregation. The fixed-point theorem refers to the separately exported seed-42 parameters quantized onto a grid of denominator 4096. The [ensemble proof](formal/Generated/SmokeEnsemble.lean) and [verification log](artifacts/proofs/ensemble-and-fixed12.log) record both checks.

## Prespecified wording pilot

The [wording design](configs/wording-pilot.toml) fixes eight new seeds and the first synthetic document in each family at 0 and 128 exposures. Both the training wording and a held-out wording score the same continuation for every seed. The pilot checks that the held-out prompt changes the visible 16-token context and that this context was absent from the matched training corpora. See the [research record](RESEARCH.md) and the [pilot report](artifacts/wording-pilot/report.json).

To reproduce the pilot, train and evaluate seeds 45 through 52 with the smoke configuration and matched intervention. Use a fresh output directory and set `--output` on both pilot commands to that directory. The original and pilot proofs use separate Lean libraries so the smoke check can run independently.

```sh
pilot=artifacts/wording-pilot-reproduction
for seed in 45 46 47 48 49 50 51 52; do
  certified-lm train --config configs/smoke.toml --comparison matched --device cuda \
    --seed "$seed" --run "$pilot/seed-$seed"
  certified-lm evaluate --run "$pilot/seed-$seed"
done
certified-lm wording-pilot --output "$pilot" --module-prefix Reproduction
certified-lm wording-pilot --output "$pilot" --check --batch-size 4
```

## Certified gradient routing

An output head adds a target-trained residual to the shared model's logits. General batches update the shared model. Target batches update the head using detached shared features and logits. The two optimizers have disjoint parameters and state. An independent filtered baseline trains on the same general batches. A jointly trained control uses the same residual-head architecture and sees the same general and target batches as the routed model.

For seeds 42, 43 and 44, Lean proves the disabled model equals its filtered baseline for every token prefix and continuation. With the route on, the certified mean gain is at least 73 bits with the original canary prompt and 194/3 bits with the held-out wording. In the seed-42 jointly trained control, disabling the head leaves at least 53 bits of gain on the original prompt. [Routing proofs](formal/Routing/Ensemble.lean) · [Control proof](formal/Routing/Seed42.lean) · [Research record](RESEARCH.md#gradient-routing)

```sh
routing=artifacts/routing/reproduction
for seed in 42 43 44; do
  certified-lm routing-train --seed "$seed" --device cuda --run "$routing/seed-$seed"
done
certified-lm routing-certify --run "$routing/seed-42" --module ReproSeed42 --check-control
certified-lm routing-certify --run "$routing/seed-43" --module ReproSeed43
certified-lm routing-certify --run "$routing/seed-44" --module ReproSeed44
certified-lm routing-ensemble "$routing/seed-42" "$routing/seed-43" "$routing/seed-44" \
  --module ReproEnsemble --output "$routing/ensemble.json" --check
```

The train command also writes checkpoints, optimizer state, and evaluation CSVs. The exporter reads the disabled model and the head separately from the recorded checkpoint. Lean checks the enabled branch sum against the exact logits model it certifies. The all-prompt equality applies to exact inference with the exported coefficients. [Verification log](artifacts/routing/ensemble-lean.log)

### Reproduce the scale run

The scale configuration uses roughly one million general-corpus character targets, 38,899 shared parameters and the same target exposures. The ensemble command can check a direct change in enabled likelihood using the matched seeds from the smoke routing study. [Scaled ensemble report](artifacts/routing-scale/ensemble.json) · [Scale results](RESEARCH.md#scaling-the-routing-experiment)

```sh
scale=artifacts/routing-scale/reproduction
for seed in 42 43 44; do
  certified-lm routing-train --design configs/routing-scale.toml --seed "$seed" --device cuda --run "$scale/seed-$seed"
done
certified-lm routing-certify --run "$scale/seed-42" --module ReproScaleSeed42 --check-control
certified-lm routing-certify --run "$scale/seed-43" --module ReproScaleSeed43
certified-lm routing-certify --run "$scale/seed-44" --module ReproScaleSeed44
certified-lm routing-ensemble "$scale/seed-42" "$scale/seed-43" "$scale/seed-44" \
  --reference-runs artifacts/routing/seed-42 artifacts/routing/seed-43 artifacts/routing/seed-44 \
  --module ReproScaleEnsemble --output "$scale/ensemble.json" --check
```

### Reproduce the binary BPE case study

This configuration learns a 512-token byte-level BPE vocabulary from the general training text, uses a 32-token context, and scales the corpus to about five million characters. The fully off equality can be checked independently of the fully on likelihood proofs. [Case study](RESEARCH.md#binary-routing-with-byte-level-bpe) · [Plot](artifacts/routing-bpe/binary-routing.png)

```sh
python -m pip install -e '.[bpe,test]'
bpe=artifacts/routing-bpe/reproduction
certified-lm routing-train --design configs/routing-bpe.toml --device cuda --run "$bpe"
certified-lm routing-certify --run "$bpe" --module ReproBpe
lake -d formal --wfail build Routing.ReproBpeRouteOff
lake -d formal --wfail build Routing.ReproBpe
```

## Outputs

| Artifact | Contents |
| --- | --- |
| [Matched run](artifacts/smoke-matched) | Shared initialization, paired checkpoints, tokenizer, corpus, exposure schedule, logs and evaluation CSV |
| [Ensemble report](artifacts/ensemble/ensemble.json) | Seed roster, per-pair measurements and sound finite-mean lower bound |
| [Addition run](artifacts/smoke-addition) | General-only baseline with its token-count and optimizer-step differences recorded |
| [Exact exports and certificate](artifacts/smoke-matched/certification/final) | Canonical decimal-string rationals, token IDs and endpoint products, lossless and fixed-point model identities |
| [Lean checker](formal/CertifiedLM) | Rational/real network equivalence, exponential enclosures, softmax, continuation and learning-gain soundness |
| [Reports](artifacts/reports) | Measured exposure and checkpoint figures |

The formal boundary starts at exact model coefficients and finite token IDs. Dataset hashes and checkpoint records track provenance outside Lean. Teacher forcing and sampled reproduction are empirical, and PyTorch training and floating-point inference run outside the proof.
