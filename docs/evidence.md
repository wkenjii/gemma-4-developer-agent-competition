# Evidence behind the case study

Run `python3 -B analysis/reproduce.py --check` from the repository root to regenerate and verify the published evaluation metrics. The inputs retain paired, anonymized counts, outcome categories, replay scores and selected observations. The separate [source digest ledger](../evaluation/source_sha256.json) fingerprints the archived inputs used in the audit. Readers with authorized copies can compare SHA-256 digests. A digest alone cannot establish how an artifact was produced. [Reduced evidence and field definitions](../evaluation/README.md) · [Recomputed metrics](../analysis/metrics.json)

<a id="early-baseline-and-prompt-pilot" name="early-baseline-and-prompt-pilot"></a>

## Initial baseline investigation and edit-readiness prompt pilot

The failure log from the Initial baseline investigation (Experiment 0) reviewed ten distinct tasks and identified several points where progress stalled, including issue interpretation, localization, deciding to edit and executing an exact replacement. One case located the correct response classes and proposed a plausible deprecation mechanism. The log records two missing-span errors, then a further attempt rejected at the budget limit and a timeout without a patch. Other archived runs of that same task had different edit outcomes. The earlier baseline example comes from the qualitative failure log.

The comparison table for the Edit-readiness prompt pilot (Experiment 1B) records ten distinct matched tasks. Each arm solved 0/10 and produced a reported nonempty change on 1/10, on different tasks. In the reviewed pair, the baseline trace contained no edit calls and the edit-readiness trace recorded two successful edits. The paired evaluation still scored both as unresolved. Nonempty changes and applied edits measure different stages of delivery. [Reduced pilot table](../evaluation/prompt_pilot.json)

## Historical evaluations

The seven-task cohort contains six tasks from one repository and one from another. Each run supplied one rollout per task. The Single-agent baseline (Experiment 7B) came from two archived result groups, with two and five matching records. The Edit-supervised SFT (Edit-SFT) evaluation and the Recovery-study run have identical archived system and task prompts across the seven pairs. Relative to the Single-agent baseline, the later runs added a verification instruction and raised the charged-tool allowance from 28 to 30. The task prompts specify eight minutes and 80 turns. The baseline and Edit-SFT candidate YAML agree on the named 31B QAT model and declared sampling settings. Effective parameters and the full historical serving environment remain unverified. [Run settings](../experiments/README.md)

| Run | Schema-valid edits / attempts | Applied edits / attempts | Verified tasks / scored tasks |
| --- | ---: | ---: | ---: |
| Single-agent baseline | 17/26 | 9/26 | 2/7 |
| Edit-SFT | 109/109 | 18/109 | 2/7 |
| Recovery-study run | 313/313 | 8/313 | 1/7 |

The Single-agent baseline and Edit-SFT solved the same two tasks. The first edit applied on six Edit-SFT tasks, and the median number of prior logged calls before a successful source modification was 13 for the baseline and 2.5 for Edit-SFT, conditional on reaching that milestone. The analysis found edit-only fields on 251 of 451 Edit-SFT non-edit calls and zero of 145 baseline non-edit calls. This counts parsed arguments captured in the trace. It leaves open where the serving and tooling stack accepted or discarded extra fields.

Validity requires three string-valued edit fields for path, old text and replacement, and a Boolean optional multiple-match flag when it is present. An applied edit requires a successful tool response. An attempt may be logged even when rejected under the charged-tool budget. Verified success comes from the evaluator’s recorded resolution field. Each task contributes one score, while repeated calls within a task contribute many edit attempts. [Reduced paired observations](../evaluation/historical.json)

## Termination

Edit-SFT recorded 488 of 560 tool calls and 4,645,356 of 5,075,661 trace-reported prompt plus completion tokens after the first successful submission acknowledgment on each task. The 91.5% includes sequences following empty acknowledgments and useful later work. In one passing task, a nonempty acknowledgment and a status check were followed by 74 more successful submission acknowledgments of the same size, with no intervening edits. Another task recorded four applied edits after its first acknowledgment.

Edit-SFT recorded zero thinking text on 553 tool-calling decisions after each task’s first tool turn. A scripted CPU control shows that a second successful submission can occur in one invocation and that a tool-free final response ends the scripted invocation. A separate non-streaming CPU parser and recorder control retained a scripted thought through the tested pipeline. These observations leave the reason for the historical continuations and the model’s underlying reasoning open. [Reduced paired observations](../evaluation/historical.json) · [Control source fingerprints](../evaluation/source_sha256.json)

<a id="fixed-context-diagnostic" name="fixed-context-diagnostic"></a>

## Fixed-context policy diagnostic

The paired replay used the same serialized input within each fixture and generated one continuation per arm with greedy decoding on vLLM 0.19.1, seed 3407 and a 512-token output cap. The archived replay manifest recorded the Edit-SFT weight identity. The comparator was base 31B. The selected histories cover four decisions across three distinct task histories.

| Fixture | Base opener probability | Edit-SFT opener probability | Archived grading |
| --- | ---: | ---: | --- |
| Initial localization | Outside returned top 20 | 0.46% | Both searched appropriately |
| After source read | 0.055% | 99.90% | Base reread without a focused question. Edit-SFT proposed a grounded edit |
| After confirmed submission | 0.116% | 81.42% | Base read again and Edit-SFT resubmitted. Both continued unnecessarily |
| After identical-string rejection | 1.10% | 84.49% | Base reinspected the source. Edit-SFT repeated the rejected edit |

These probabilities measure tool-opener token 48 at the first generated position. A response that begins with another token can still call a tool later. Missing values denote a token outside the returned top 20. The project graded one improvement, one regression, one appropriate tie and one inappropriate tie. The replay observed the next proposed action under the frozen input. The consequences of taking that action remain unmeasured. [First-position log probabilities and grades](../evaluation/fixed_context.json)

### First-token loss ablation

The proposed ablation would zero the direct loss on 159 of the 15,003 original supervised terms, retaining the tokens in the input and the original gradient-accumulation denominator. The predefined gate required worse action quality together with a higher immediate tool-opening probability on two distinct histories. One qualified. The ablated adapter was never trained. [Experiment configuration](../experiments/README.md) · [Data and training evidence](data-training.md)

<a id="experiment-9" name="experiment-9"></a>

## Failure-conditioned SFT study

The study (Experiment 9) added 20 pairs with the same supervised target IDs in each training arm. The recovery history included a deliberately rejected edit and its actual tool feedback. Both arms saved 179-example training runs with 16,525 supervised tokens, the same initialization and 23-update schedule, and a common 40-example validation set. The common validation loss covers the original edit supervision. The matched clean-history efficacy evaluation and the frozen 15-context panel lack recorded scores. [Run settings](../experiments/README.md) · [Training receipts](../training/historical_runs.json)

The Recovery-study run is the sole archived seven-task evaluation from the study and was reported as recovery. All 724 tool calls in the saved traces record the shared alias `main_lora`. The separately saved clean and recovery exports match their own training checkpoints and have distinct digests. The archive lacks a runtime receipt tying the evaluated alias to either exact digest. The run measures descriptive changes relative to Edit-SFT.

| Recorded outcome | Edit-SFT | Recovery-study run |
| --- | ---: | ---: |
| Edit attempts | 109 | 313 |
| Identical nonempty argument pairs | 87 | 0 |
| Explicit identical-string rejection | 47 | 0 |
| Budget rejection | 40 | 151 |
| Missing old span | 3 | 124 |
| Empty old string | 0 | 29 |
| Ambiguous old span | 1 | 1 |
| Applied | 18 | 8 |
| Applied / attempts without a budget rejection | 18/69 | 8/162 |

The 87 identical nonempty Edit-SFT argument pairs consist of 47 explicit identical-string rejections and 40 budget rejections. The Recovery-study run had 560 model turns and 724 tool calls, including 82 turns with three calls. The audit matches each tool call to its observation by order and tool name within a batch. Across 124 missing-span errors, 70 had an immediate identical edit as the next call, and in 17 instances the immediate follow-up had already been emitted by the same model turn. Within-turn ordering does not establish that the next call had access to the preceding error. [Reduced paired observations](../evaluation/historical.json)

In one server-sent events example, the agent resolved an ambiguous match using a larger source span and submitted a nonempty patch. It then made 21 consecutive edits rejected for missing old text without rereading. Some attempts targeted text previously changed by the agent. The saved patch omitted an expected line-ending case and used wording that differed from the benchmark expectation. The evaluator returned a failing result, and the archived logs lack case-level output identifying the failing assertion. The agent ran no tests on that task.

Removing the pair with the passing Edit-SFT patch and repeated submissions leaves Edit-SFT and the Recovery-study run at 1/6 solved each. This sensitivity check illustrates the influence of one task on the headline result. Selection of development tasks and missing serving provenance limit attribution. [Sensitivity result](../analysis/metrics.json)

## SFT-as-Context

A later CPU feasibility study considered using the Edit-SFT model’s proposed next action as context for a base-model decision. The proposed test is an offline, single-decision comparison of suggestions under an identical second-pass prompt. Both arms retain the same original history and base decoder. One receives the base model’s saved proposed action and one receives the Edit-SFT model’s. Three selected states would require six new completions. Cached base and Edit-SFT outputs supply the direct-comparison reference, and the initial localization fixture is an offline control where the two canonical proposals match. A CPU audit established prompt preservation for the design. The new completions and any resulting improvement remain unmeasured. No candidate actions would be executed in that comparison. [Feasibility source fingerprint](../evaluation/source_sha256.json)
