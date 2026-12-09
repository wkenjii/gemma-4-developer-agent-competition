# Edit supervision and recovery in a Gemma 4 coding agent

**Research companion to “I taught a coding agent to make valid edits. It still got stuck.”** This case study asks whether teaching a coding agent to construct tool calls improves what it does after a tool responds. The repository contains research code, recorded measurements, and a CPU reproduction of the public analyses. The Substack article link will be added after publication.

<a id="run-the-cpu-checks" name="run-the-cpu-checks"></a>

## Quick start

Use Python 3.10 or newer and Git with SHA-256 repository support. The published metric check and the core tests run on CPU with the bundled files and Python’s standard library.

```sh
git clone https://github.com/wkenjii/gemma-4-developer-agent-competition.git
cd gemma-4-developer-agent-competition
python3 -B analysis/reproduce.py --check
python3 -B -m unittest discover -s tests -v
```

The metric check prints `Released metrics match the reduced evidence.` The tensor test runs when PyTorch is installed. The rest of the suite runs with standard-library Python.

- **Redraw the figures.** The script redraws six figures on CPU with Pillow and a local font. [Figure setup](docs/reproduction.md#redraw-the-six-figures)
- **Train or evaluate a model.** Training uses a compatible Linux GPU environment, a Gemma 4 checkpoint, and a prepared split. Evaluation also requires separately distributed harness and task assets. [Training setup](docs/reproduction.md#build-data-and-train-with-authorized-inputs) · [Evaluation setup](docs/reproduction.md#serve-and-evaluate)

## What happened

| Recorded outcome | Single-agent baseline | Edit-SFT | Recovery-study run |
| --- | ---: | ---: | ---: |
| Schema-valid edit attempts | 17/26 | 109/109 | 313/313 |
| Applied edit attempts | 9/26 | 18/109 | 8/313 |
| Verified tasks solved | 2/7 | 2/7 | 1/7 |

Edit-supervised SFT (Edit-SFT) supplied every required edit argument and applied its first edit on six of seven tasks. It solved the same two tasks as the Single-agent baseline. The baseline used different prompts and tool allowances. The seven reused development tasks support a descriptive comparison. Repeated calls can dominate attempt-level rates.

The Recovery-study run logged zero identical nonempty replacements and fewer applied edits. Both matched adapters from the Failure-conditioned SFT study trained. The operator identified the sole archived seven-task evaluation as recovery, and both adapters shared the recorded serving alias. The exact served adapter remains unverified, and the effect of adding recovery history remains unmeasured.

![Schema-valid edit calls, applied edits, and verified solves for the Single-agent baseline, Edit-SFT, and the Recovery-study run.](figures/evaluation-chain.png)

In the Fixed-context policy diagnostic, Edit-SFT proposed a grounded edit after seeing the source and repeated a rejected edit after identical-string feedback. These were single next-action comparisons on four fixed contexts. The First-token loss ablation was implemented and its training gate was unmet.

![Fixed-context policy diagnostic comparing base 31B and Edit-SFT first-token opener probabilities on four frozen histories.](figures/fixed-context-probe.png)

## Pipeline

1. Mine public Git history at recorded revisions. Exclude candidate fixes that overlap the supplied benchmark manifest and quarantine ambiguous matches.
2. Form an edit demonstration from the parent source and a uniquely matching span. Use the native parser and edit tool to confirm that the demonstration reproduces the expected file. Behavioral regression checks are tracked separately.
3. Split related examples as groups and export token IDs and completion labels. Mask context and padding with `-100`. Train LoRA on the target completion using causal token alignment.
4. Serve an adapter through the evaluation harness. Audit schema validity, actual edits, termination, and verifier outcomes separately. Use fixed-context replay to compare one decision under matched inputs.

The historical scan visited 13,937 commits and accepted 199 native-valid examples. The split contained 159 training and 40 validation rows. Twelve selected examples had recorded fail-to-pass regression checks. [Dataset and training methods](docs/data-training.md)

## Repository

| Path | Contents |
| --- | --- |
| [data/](data/) | Git mining, overlap screening, edit validation, split and token preparation, and an original fixture |
| [training/](training/) | LoRA trainer, first-token mask, matched data export, and checksum-pinned Failure-conditioned SFT study replay code |
| [evaluation/](evaluation/) | Sanitized historical counts and Fixed-context policy diagnostic measurements |
| [analysis/](analysis/) | Metric extraction and checks against committed measurements |
| [figures/](figures/) | Ten Substack figures and a script that redraws six from the released evidence |
| [tests/](tests/) | Dataset and loss-mask validation |
| [docs/](docs/) | Evidence, reproduction, claim mapping, validation, and publication review |

## Experiment index

| Experiment | Status |
| --- | --- |
| Initial baseline investigation | Qualitative audit recorded. |
| Edit-readiness prompt pilot | Ten paired cases recorded. Neither prompt arm solved a task. |
| Starter scaffold evaluation | Evaluated separately from the main comparison. |
| Single-agent baseline | Evaluated. Seven paired development cases were assembled from two archived runs. |
| Preliminary SFT pilot | Evaluated. Adapter routing was unverified and this run is outside the main comparison. |
| Edit-supervised SFT (Edit-SFT) | Trained and evaluated. The archive records adapter checksums and routing. |
| Fixed-context policy diagnostic | Eight continuations evaluated on four saved histories. |
| First-token loss ablation | Implemented. The gate required two distinct harmful histories and observed one. No ablation training ran. |
| Failure-conditioned SFT study | Both arms trained. Serving identity in the Recovery-study run remains unresolved. Matched evaluation is incomplete. |
| SFT-as-Context pilot | Feasibility audited. The paired pilot is a proposal. |

[Historical identifiers and experiment crosswalk](experiments/README.md#public-names-and-historical-identifiers)

## Reproducibility and next steps

Training rows, weights, raw benchmark traces, official task assets, and verifier artifacts remain external. The historical runs have not been independently rerun. Recorded thoughts describe the trace recorder's output. [Evidence and limitations](docs/evidence.md) · [Publication review](docs/publication-safety.md)

The immediate research question is whether the two trained adapters make different decisions on the 15 frozen contexts under matched conditions. Longer-term directions include preserving parent-model capabilities, learning from policy-generated failures, and testing verifier integrity before optimizing against execution rewards.

Thanks to Google DeepMind, the competition organizers, and the maintainers of Requests, HTTPX, Rich, and FastAPI. The study draws on work about developer-patch supervision, failure recovery, and explicit reasoning traces. [Competition](https://www.kaggle.com/competitions/gemma-4-developer-agent) · [From Patches to Trajectories](https://arxiv.org/abs/2605.21996) · [PALADIN](https://arxiv.org/abs/2509.25238) · [Reasoning-Trace Collapse](https://arxiv.org/abs/2605.21127)

[Blog claim-to-artifact map](docs/blog-claims.md) · [Validation report](docs/validation.md) · [Proposed software license](LICENSE)
