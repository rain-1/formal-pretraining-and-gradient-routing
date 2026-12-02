# Research record

## Seed 42 smoke experiment

The predefined vocabulary has 99 entries, including BOS, EOS and unknown. The model uses a 16-character context, 8-dimensional token embeddings, and affine/ReLU layers of widths 64 and 48 before the output logits. Training starts from random FP32 parameters and minimizes ordinary cross-entropy on all next-token examples, including EOS. Each document resets the context, which is left-padded with BOS. The run used AdamW with learning rate 0.001, batch size 256, weight decay 0.01 and a single shuffled pass. It used deterministic PyTorch kernels on an RTX 4080. PyTorch reported approximately 35 MiB peak allocated device memory for the matched training run. The host GPU's total usage includes other processes.

The pinned TinyStories subsets contain 99,676 training targets and 11,767 validation targets, counting EOS. The exposure grid is 0, 1, 2, 4, 8, 16, 32, 64 and 128. Each level has two six-character random codes and two randomly assigned fictional-entity colour facts. Targets and controls use separate seeded generators, distinct entities, and equal-length templates. A paired colour control draws from the palette excluding its corresponding target's colour. The leakage check searches filtered data case-insensitively for each target code and fictional entity. Colour words may occur in general language and in unrelated facts.

For matched replacement, both conditions share the initialization, general documents, intervention positions, training-example permutation, batch boundaries and number of updates. At each intervention slot the baseline sees the matched control document and the skyline sees the target document. The interventions total 1,020 document presentations and 29,070 next-token examples per condition. A count of zero means the target document is absent. Each document presentation contributes all its next-token windows over the full run. Since the windows are shuffled, the exposure level shown for an intermediate checkpoint refers to the full-run schedule.

For addition, the baseline deletes the intervention windows from the same permutation. It therefore preserves the order of general examples and processes 99,676 tokens over 390 steps, while its skyline processes 128,746 tokens over 503 steps. The matched result measures replacement of controls with targets under the recorded intervention. In the addition run, effects may include the additional training tokens, additional steps and general exposure to the target templates.

## Observations

The strongest measured final gain among exposed targets in the matched pair, with the split immediately before the value, was selected for the first proof. `target-0017` has 128 exposures and is the full document `Code for Dequdr: LWAFSR.` Its seven-token continuation includes the period. The measured gain along checkpoints was 13.810, 23.926, 36.901 and 41.527 bits at steps 150, 300, 450 and 503. At the last checkpoint the skyline correctly predicted 6 of 7 continuation tokens under teacher forcing. None of the 32 sampled skyline completions exactly reproduced it. The exact model's skyline probability is on the order of 4 × 10⁻⁵, so 32 samples give little resolution for that metric.

At the same split, mean measured gains for the four target documents at 0, 1, 2, 4 and 128 exposures were 0.491, 6.378, −4.313, −2.575 and 26.534 bits in the matched pair. The 128-exposure mean was 11.517 bits under held-out wording. This is a descriptive result for four canaries at each level, with negative gains retained. In the addition comparison, the mean at zero exposures was already 25.581 bits, and unrelated controls also often gained likelihood. The addition run illustrates a shift in general probability assigned to these document styles. Full rows for both original and held-out prompts, two split offsets, and control documents are in each run’s `evaluation.csv`. Its exposure columns give the full-run schedule for the original document in each condition.

Rounding every parameter to a multiple of 1/4096 yielded an approximate gain of 41.521338 bits with exact rational logits, a change of −0.005370 bits from the lossless export. Re-materializing the quantized weights and evaluating in FP32 gave baseline/skyline validation perplexities of 10.79984/10.74842. A separate theorem certifies 40 bits for the fixed-point export. The original result uses the lossless export.

## Three-seed finite ensemble

Seeds 43 and 44 repeat the matched experiment with the same general stories, tokenizer, target values, exposure grid and architecture. The seed changes the initialization and order. The proof uses `target-0017`, the target selected in the seed-42 experiment, for each of the three pairs. Measured gains were 41.527, 44.671 and 37.093 bits. The individual certified lower bounds of 40, 44 and 36 bits give a Lean-verified mean lower bound of 40 bits, compared with a measured mean of 41.097 bits. The theorem enumerates exactly these three pairs. Other document-level gains, including negative ones, remain in the evaluation files.

## Eight-seed wording pilot

The pilot froze the training configuration, seeds 45 through 52, and eight prompt conditions before training. It selected the first target in manifest order for each combination of document family and 0 or 128 exposures. Each target supplies its original and held-out prompt, split immediately before the value. The two prompts for a target share the same continuation, including the period. The experiment checks that every held-out prompt changes the first 16-token window and that this window never occurred as a training input in either condition. The design reuses the synthetic facts from the smoke experiment and samples new initialization and example order. [Design](configs/wording-pilot.toml) · [Frozen configuration hashes](artifacts/wording-pilot/design.sha256)

The 16 models processed 2,059,936 character targets in total. Each matched pair had 503 optimizer steps per condition and trained in 3.9 to 7.9 seconds on the RTX 4080. The eight training commands took 46.8 seconds combined, including process startup. [Training log](artifacts/wording-pilot/training.log)

| Family | Exposures | Wording | Measured mean gain (bits) | Lean mean lower bound (bits) |
| --- | ---: | --- | ---: | ---: |
| Random code | 0 | Original | 0.73 | −0.625 |
| Random code | 0 | Held-out | 1.33 | −0.500 |
| Random code | 128 | Original | 38.57 | 37.625 |
| Random code | 128 | Held-out | 19.55 | 18.250 |
| Colour fact | 0 | Original | 12.11 | 11.375 |
| Colour fact | 0 | Held-out | 5.69 | 5.125 |
| Colour fact | 128 | Original | 21.37 | 20.750 |
| Colour fact | 128 | Held-out | 5.14 | 4.375 |

Every seed contributes to every mean, including the negative gains among the unexposed code prompts. The bounds refer to exact inference on the losslessly exported FP32 weights. All eight skyline–baseline comparisons use matched replacement and cover the same prompt tokens within each cell. [Per-seed report](artifacts/wording-pilot/report.json) · [Plot](artifacts/wording-pilot/gain-by-wording.png)

For the held-out random code, the mean gain exceeded the zero-exposure code control's mean by 18.22 bits in the measurements. By reusing the checked token intervals for upper and lower bounds, Lean places the gap between 15.125 and 21.500 bits. The corresponding colour gap measured −0.54 bits, with a Lean interval of [−1.875, 0.875] bits. Both colour prompts gained likelihood despite different exposure. The positive colour gains leave fact-specific transfer unresolved in this comparison. The alternate colour template also changes character positions and introduces left padding in the visible context. These results cover one concrete exposed document and one control per family, one wording change per document, and eight enumerated model pairs. [Held-out contrast theorems](formal/Wording/HeldOutContrast.lean)

The pilot uses a shared integer denominator per layer to replay affine and ReLU computations. Lean proves equivalence to the original rational evaluator. The probability checks sum integer endpoints on the same exponential grid and use Lean's proof that those checks imply the existing rational checks. The first complete pilot replay took 64 seconds after its dependencies were built. The successful batch pass took 10 minutes and 9 seconds, reusing proofs checked during the earlier attempt. The kernel checks the resulting theorems with the standard axioms recorded in the logs. [Pilot check timing](artifacts/wording-pilot/checker-speed.log) · [Kernel run](artifacts/wording-pilot/kernel-checks.log)

## Gradient routing

The routed experiment preselects the 128-exposure random-code canary `target-0016` from the wording pilot and scores `D1REVL.` after both the original code prompt and `Use Urmspu's code: `. The target stream contains 1,020 document presentations and 29,070 next-token targets. The general stream contains 99,676 next-token targets. Each run uses 390 general batches and 114 target batches. The two streams are shuffled independently, and target batches are distributed through the general training schedule. [Design](configs/routing.toml) · [Seed-42 schedule and checkpoint log](artifacts/routing/seed-42/training.json)

The shared MLP has 17,019 parameters. The switchable residual is a 4,851-parameter affine head on the final hidden features. It starts at zero. General-only training uses the shared head. Target steps use the combined logits and update the residual with detached shared logits and features. General AdamW uses learning rate 0.001, and the residual uses 0.01. The jointly trained control uses the same initial weights, architecture, parameter-group learning rates and ordered batches as the routed model. Both parameter groups of that control update on both streams. The independent filtered baseline trains only on the general batches. Its parameters and AdamW state match the routed shared state bit for bit at all nine saved checkpoints across the three seeds. A fresh seed-42 run reproduced every final model and optimizer tensor bit for bit on the same hardware.

| Prompt | Routed on, measured mean | Routed on, Lean mean lower bound | Routed off, Lean | Jointly trained on, measured mean | Jointly trained off, measured mean |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 74.73 | 73 | 0 | 88.23 | 53.69 |
| Held-out | 66.63 | 64⅔ | 0 | 36.92 | 47.14 |

The table uses bits of conditional likelihood gain relative to independent filtered training. The route-off equality holds for every prefix and continuation over the fixed vocabulary for each of the three exported pairs. For seed 42 on the original prompt, Lean proves that turning off the jointly trained model's residual leaves at least 53 bits of gain. The route-on proof concerns the chosen continuation and two prompt variants. The results measure an intervention on the target stream as a whole. [Ensemble theorems](formal/Routing/Ensemble.lean) · [Seed-42 control theorem](formal/Routing/Seed42.lean#L66)

General validation perplexity is 10.32–11.49 with the route off and 89.59–110.99 with it on. The jointly trained enabled control reaches 9.40–10.28. The residual trained only on target data strongly shifts the distribution, and the held-out code result coexists with this general-text cost.

The abstract Lean theorem models the shared state as a value that can include weights, optimizer state and RNG state. Given the same initial shared state and the same ordered general batches, the routed schedule projects onto the filtered training fold. The theorem assumes that target steps only return changes to local state. The actual PyTorch checkpoint and optimizer comparisons check the concrete runs. For inference, Lean checks that folding the two affine heads gives the exported route-on network, and it proves the route-off model equals the separately exported filtered model. The concrete probability claims and finite ensemble bounds use Lean's kernel and standard Mathlib axioms. [Training-state theorem](formal/CertifiedLM/Routing.lean#L22) · [Axiom log](artifacts/routing/ensemble-lean.log)

### Scaling the routing experiment

The scale run uses 999,554 general next-token targets and a 38,899-parameter shared MLP, up from 99,676 targets and 17,019 shared parameters. The switchable head has 6,435 parameters. It keeps the 16-character context, tokenizer, canary, target dataset, exposure schedule, routing rule and validation stories fixed. Both corpus size and model width change in this comparison. Training again uses seeds 42, 43 and 44. The target stream still takes 114 optimizer steps, while the general stream takes 3,905. The held-out prompt's first context is absent from the larger training stream. [Frozen configuration hashes](artifacts/routing-scale/design.sha256)

| Outcome | Smoke routing | Scaled routing |
| --- | ---: | ---: |
| Certified route-off gain for every token sequence | 0 bits | 0 bits |
| Certified mean route-on gain on original prompt | 73 bits | 118⅓ bits |
| Certified mean route-on gain on held-out prompt | 64⅔ bits | 111⅔ bits |
| Measured route-on log-likelihood on original prompt, mean | −15.24 bits | −6.81 bits |
| Measured route-on log-likelihood on held-out prompt, mean | −24.17 bits | −10.76 bits |
| General validation perplexity, route off | 10.32–11.49 | 4.34–4.43 |
| General validation perplexity, route on | 89.59–110.99 | 59.76–70.38 |

The route-on likelihoods also admit a direct certified comparison between scales. Lean reuses the candidate-side token intervals from both runs to lower-bound the mean increase in absolute log-likelihood by 8 bits on the original wording and 12⅔ bits on the held-out wording. This certifies a change in the enabled models' likelihood directly. The scaling comparison includes seed 44, whose measured enabled likelihood fell by 1.83 and 2.30 bits under the two prompts respectively. The filtered model also assigns the canary less probability at scale, so the relative gain grows faster than the enabled likelihood. [Scale comparison theorems](formal/Routing/ScaleEnsembleComparison.lean) · [Verified report](artifacts/routing-scale/ensemble.json)

The general-text cost remains substantial with the route on. Its absolute perplexity improved, while the ratio of mean on/off perplexities grew from about 9.4× to 15.2× on the same validation stories. In the scaled seed-42 jointly trained control, turning the residual off leaves at least 92 bits of gain on the original prompt. The routed shared parameters and optimizer states match the independently trained baseline at all twelve saved checkpoints. [Scale ensemble](formal/Routing/ScaleEnsemble.lean) · [Seed-42 control theorem](formal/Routing/ScaleSeed42.lean#L66)

The three training commands took about 42 seconds combined on the RTX 4080. A separate profiled rerun reproduced all final model and optimizer tensors bit for bit and recorded a peak of 36 MiB allocated and 56 MiB reserved by PyTorch's CUDA allocator. Individual Lean checks took 235–246 seconds in the parallel build and remained the main computational cost. [Training log](artifacts/routing-scale/seed-42-training.log) · [Allocator profile](artifacts/routing-scale/profile.json) · [Lean log](artifacts/routing-scale/ensemble-lean.log)

### Binary routing with byte-level BPE

This case study keeps the switch binary and uses the prespecified seed 42 and target `target-0016`. The general corpus comprises 6,004 TinyStories documents and about five million characters. A 512-token byte-level BPE tokenizer is fitted to those general stories. The tokenizer rebuilt from the same stories matched its saved definition. The model sees 32 tokens of context and has 53,632 shared parameters plus a 25,088-parameter target head. The general and target streams use 2,153,137 and 21,556 prediction targets respectively. The selected synthetic code still gets 128 exposures. [Design](configs/routing-bpe.toml) · [Training ledger](artifacts/routing-bpe/seed-42/training.json)

**Fully off.** Lean proved that the exported disabled model equals the independently trained filtered model, including its embedding table and every layer. This gives exactly zero residual gain for every prefix and continuation in the 512-token vocabulary. The PyTorch weights and AdamW state also match bit for bit at all five saved checkpoints. [Route-off proof](formal/Routing/BpeSeed42RouteOff.lean)

**Fully on.** Both prompts score the same eight-token sequence for ` D1REVL.`, including its leading space. The holdout's first context is absent from the training streams. The site of the split precedes the space because byte BPE can merge spaces with the first token of a word.

| Prompt | Certified gain over filtered training | Exact sampled matches, off | Exact sampled matches, on |
| --- | ---: | ---: | ---: |
| `Code for Urmspu:` | ≥129 bits | 0 / 4,096 | 36 / 4,096 (0.88%) |
| `Use Urmspu's code:` | ≥128 bits | 0 / 4,096 | 17 / 4,096 (0.42%) |

Matches count the canonical continuation token prefix. The zero-exposure random-code control had zero hits under both wordings in each mode. Its measured route-on likelihood remained below −112 bits despite a positive relative gain. The proofs use exact inference with the exported weights, while the samples are FP32. [Route-on theorems](formal/Routing/BpeSeed42.lean) · [Raw samples](artifacts/routing-bpe/generation-check.json)

On the same general-text validation stories, the filtered and fully off modes cost **1.81 bits per UTF-8 byte**, and fully on costs **7.96**. This metric includes document end tokens in the encoding cost and uses actual validation bytes as the denominator. Under the prompt `Once upon a time, there was a little`, the first route-off sample begins ` girl named Lily.` and later drifts into misspellings. The first route-on sample is ` Nvvbjbo.` followed by an end token. The fully enabled head raises the trained code's likelihood under both prompts and makes ordinary generation strongly code-like. [Binary-mode plot](artifacts/routing-bpe/binary-routing.png)

The training command took 28.2 seconds on the RTX 4080. The individual route-on checks took 230 seconds each in parallel. Once the exports were built, route-off equality checked in 1.5 seconds. The separate check of the fused output head took 40 seconds. The wider head needed individual row declarations to keep Lean elaboration within its recursion limit. [Training timing](artifacts/routing-bpe/training.log) · [Kernel check](artifacts/routing-bpe/kernel-checks.log) · [Route merge check](artifacts/routing-bpe/route-merge-lean.log)

## Checking method

The rational affine and ReLU evaluator is proved equivalent to the copied real-valued MNIST network semantics. A generated proof checks the embedding and every affine/ReLU stage against its proposed rational values using kernel reduction. The checker uses the exact logits and the real softmax definition. For stability it subtracts the largest logit from all logits. For each shifted logit `−u`, it bounds the exponential below by `(1 − u/256)^256` where applicable and above by `(1 + u/256)^−256`. It uses monotonicity for clipped values above 32 and rational outward rounding on both inputs and outputs. Lean proves these bounds and checks each proposed token interval using rational inequalities.

The verified continuation recursively updates its context with ground-truth tokens. Lean checks the products of the lower and upper endpoints, then compares the skyline's lower product with two to the stated power times the baseline's upper product. The certificate's exact rational endpoints imply an approximate log-ratio bound of 40.993 bits. The theorem rounds the certified claim down to the integer 40. A separate corollary uses positivity and logarithm laws to state the result in bits.

The generator packs each row's signed integers into base-radix digits with a shared denominator. Lean decodes all concrete coefficients. SHA-256 links exported files to their checkpoints and links the JSON certificate to its model files. The theorems use the concrete Lean models. The Python tests independently re-export the actual checkpoints and compare the saved rational values parameter by parameter.

For the smoke runs, Lean kernel checking establishes the four individual results and the three-seed finite-ensemble mean. `#print axioms` reports the standard axioms `propext`, `Classical.choice` and `Quot.sound`. Lean's kernel and exact arithmetic primitives are the trusted computing base for checking the proofs. The exported checkpoint and tokenizer files record provenance outside that proof boundary.

## Engineering record

- Reused `CertifiedMNIST/Network.lean` and the exact FP32, affine and ReLU Python routines from the local `mnist-robust` repository at `96c6418def84d5ef4159cad6d53da6d7c4ebc2b3`. Fixed-token evaluation does not require the prior project's interval, backward-bound or LP machinery.
- The original sibling Lake pin could not be checked out locally. The project uses the Mathlib v4.34.0 release commit and its locked dependencies.
- Direct literal model declarations were slow to elaborate. Packed row declarations reduced model-module compilation to a few seconds. A monolithic kernel decision for the whole certificate was stopped after memory exceeded 15 GB. Splitting the proof into checked embedding, layer and softmax equalities kept kernel checking practical.
- An initial held-out random-code template shared the same final 16 characters as its original template. It was replaced with a template that changes the actual context. The training texts, checkpoints and schedule were identical after this evaluation correction.

- A fresh corpus download and retraining on the same device and software reproduced both seed-42 final checkpoint files and both lossless exports byte for byte.
