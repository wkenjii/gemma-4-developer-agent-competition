# Experiment record

## Public names and historical identifiers

| Public name | Historical identifier | Scope and evidence |
| --- | --- | --- |
| Initial baseline investigation | Experiment 0 | [Qualitative review of baseline failures](../docs/evidence.md#early-baseline-and-prompt-pilot) |
| Edit-readiness prompt pilot | Experiment 1B | [Paired evaluation of a prompt intervention](../evaluation/prompt_pilot.json) |
| Starter scaffold evaluation | Experiment 6 | Earlier scaffold evaluation, separate from the main comparison |
| Single-agent baseline | Experiment 7B | [Historical pre-SFT edit outcomes and independent task scores](../docs/evidence.md#historical-evaluations) |
| Preliminary SFT pilot | Experiment 8 v1 | Earlier SFT evaluation with unverified adapter routing |
| Edit-supervised SFT (Edit-SFT) | Experiment 8 v2 | LoRA training on edit completions, with [training receipts](../training/historical_runs.json) and [task-paired scores](../docs/evidence.md#historical-evaluations) |
| Fixed-context policy diagnostic | Experiment 8 v3 diagnostic | [Four pairs of scored next actions and first-position probabilities](../docs/evidence.md#fixed-context-policy-diagnostic) |
| First-token loss ablation | Experiment 8 v3 ablation | [Implemented mask for one direct target loss term per example](../docs/evidence.md#first-token-loss-ablation). The training gate stayed unmet |
| Failure-conditioned SFT study | Experiment 9 | [Matched clean and failure-conditioned training](../docs/data-training.md#rebuilding-matched-training-arms), plus the separately archived Recovery-study run |

Historical identifiers remain in artifact names, settings and metric keys. **Recovery-study run** refers to the one archived seven-task evaluation from the Failure-conditioned SFT study. It was reported as recovery. The serving alias was shared, and the exact adapter digest is unverified. [Evaluation evidence](../docs/evidence.md#failure-conditioned-sft-study)

## Historical setup

[Recorded protocol settings](recorded-protocol.json) capture the observed budgets, decoding parameters, and evidence limits.

The “7B” in the historical identifier is a run label. The archived candidate configuration for the Single-agent baseline and the uploaded Edit-SFT configuration both name `gemma-4-31b-it-qat-w4a16-ct`. The baseline traces identify the model path as revision 2. The Edit-SFT training receipt and both Failure-conditioned SFT study receipts also identify revision 2 of the 31B QAT checkpoint. The Edit-SFT trace names the adapter alias, and its upload and training export weights match by digest. The Fixed-context policy diagnostic records a revision-2 base and the Edit-SFT adapter digest. The archived paths and settings provide model-lineage evidence with incomplete historical runtime weight and serving receipts.

| Recorded setting | Single-agent baseline candidate | Edit-SFT upload | Recovery-study run |
| --- | --- | --- | --- |
| Charged tool-call allowance | 28 | 30 | 30 in saved task prompt |
| Task time and turn allowance | 8 min / 80 | 8 min / 80 | 8 min / 80 in saved task prompt |
| Declared temperature / top-p | 0.2 / 0.95 | 0.2 / 0.95 | Unverified |
| Declared max output / thinking budget | 8,192 / 4,096 | 8,192 / 4,096 | Unverified |
| Declared thinking included | Yes | Yes | Unverified |
| Configured command timeout | 240 seconds | 240 seconds | Unverified |

Edit-SFT and the Recovery-study run have matching saved system and task prompt hashes on all seven pairs. Both sets of traces identify the same evaluator trace format, and audited pre-mutation windows matched the local source snapshots. Exact deployed checkout identity, server settings, effective tool schemas, full session histories and verifier execution transcripts remain unverified. [Evaluation evidence](../docs/evidence.md#historical-evaluations)

## Training and diagnostic scope

Edit-SFT used one epoch, 20 optimizer updates, rank-16 LoRA with alpha 32 and dropout 0, seed 3407, and four L4 GPUs. Its 159 training examples supervise an edit after a source read. The Failure-conditioned SFT study used matched clean and recovery histories, with 20 pairs of identical targets, and added a failed edit and its actual tool response to the recovery history. Both arms trained for 23 updates with the original validation set. A causal recovery comparison requires evaluating both confirmed checkpoints under matched conditions. [Training and data details](../docs/data-training.md) · [Saved counts and run receipts](../training/historical_runs.json)

The Fixed-context policy diagnostic compares the base checkpoint with the archived Edit-SFT adapter on four selected histories. Its one adverse comparison met half of the two-history gate for training with the First-token loss ablation. The later SFT-as-Context study audited prompt construction on CPU and proposed a six-completion comparison under the same base-model reader. [Fixed-context results](../docs/evidence.md#fixed-context-policy-diagnostic) · [SFT-as-Context feasibility](../docs/evidence.md#sft-as-context)

## Earlier paths

The Edit-readiness prompt pilot completed as a diagnostic. Its scores did not justify adopting that intervention as the next research direction. The earlier external SWE corpus was audited and set aside in favor of native demonstrations. The Preliminary SFT pilot was evaluated, with adapter routing unresolved. The archive contains that result for historical context. The main comparison uses Edit-SFT, whose routing has stronger evidence.
