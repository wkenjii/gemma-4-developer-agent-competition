# Experiment record

| Experiment | Intervention | Available evidence |
| --- | --- | --- |
| 7B baseline | Historical pre-SFT agent run | Task-paired edit outcomes and independent scores |
| 8 v2 | LoRA SFT on edit completions | Training receipts, adapter export digest and task-paired scores |
| First-token diagnostic | Fixed-context base/V2 replay | Four pairs of scored actions and first-position probabilities |
| First-token ablation | Remove one direct target-loss term per training example | Implemented intervention and a diagnostic gate that stayed unmet |
| Experiment 9 | Matched SFT with clean versus failure-conditioned histories | Checkpoints and training records for both arms. One separate historical evaluation reported as recovery |
| SFT-as-Context | Compare suggestions under the same base-model reader | CPU feasibility and a proposed six-completion diagnostic |

## Historical setup

[Recorded protocol settings](recorded-protocol.json) capture the observed budgets, decoding parameters, and evidence limits.

Experiment 7B is a run label. The archived candidate configuration for Experiment 7B and the uploaded V2 configuration both name `gemma-4-31b-it-qat-w4a16-ct`. The baseline traces identify the model path as revision 2. The V2 training receipt and both Experiment 9 training receipts also identify revision 2 of the 31B QAT checkpoint. The V2 historical trace names the adapter alias, while its upload and training export weights match by digest. The base-versus-V2 replay records a revision-2 base and the V2 adapter digest. The archived paths and settings provide model-lineage evidence with incomplete historical runtime weight and serving receipts.

| Recorded setting | 7B candidate | V2 upload | Experiment 9 |
| --- | --- | --- | --- |
| Charged tool-call allowance | 28 | 30 | 30 in saved task prompt |
| Task time and turn allowance | 8 min / 80 | 8 min / 80 | 8 min / 80 in saved task prompt |
| Declared temperature / top-p | 0.2 / 0.95 | 0.2 / 0.95 | Unverified |
| Declared max output / thinking budget | 8,192 / 4,096 | 8,192 / 4,096 | Unverified |
| Declared thinking included | Yes | Yes | Unverified |
| Configured command timeout | 240 seconds | 240 seconds | Unverified |

V2 and Experiment 9 have matching saved system and task prompt hashes on all seven pairs. Both sets of traces identify the same evaluator trace format, and audited pre-mutation windows matched the local source snapshots. Exact deployed checkout identity, server settings, effective tool schemas, full session histories and verifier execution transcripts remain unverified. [Evaluation evidence](../docs/evidence.md#historical-evaluations)

## Training and diagnostic scope

V2 used one epoch, 20 optimizer updates, rank-16 LoRA with alpha 32 and dropout 0, seed 3407, and four L4 GPUs. Its 159 training examples supervise an edit after a source read. Experiment 9 used matched clean and recovery histories, with 20 pairs of identical targets, and added a failed edit and its actual tool response to the recovery history. Both arms trained for 23 updates with the original validation set. A causal recovery comparison requires evaluating both confirmed checkpoints under matched conditions. [Training and data details](../docs/data-training.md) · [Saved counts and run receipts](../training/historical_runs.json)

The fixed-context diagnostic compares the base checkpoint with the archived V2 adapter on four selected histories. Its one adverse comparison met half of the two-history gate for fitting the proposed first-token ablation. The later SFT-as-Context study stops at CPU feasibility. [Fixed-context results](../docs/evidence.md#fixed-context-diagnostic) · [SFT-as-Context feasibility](../docs/evidence.md#sft-as-context)

## Earlier paths

Experiment 1B completed as a diagnostic prompt pilot. Its scores did not justify adopting that intervention as the next research direction. The earlier external SWE corpus was audited and set aside in favor of native demonstrations. Experiment 8 v1 was evaluated, with adapter routing unresolved. The archive contains that result for historical context. The main comparison uses V2, whose routing has stronger evidence.
