# Gemma 4 coding-agent post-training

**Research companion to “I taught a coding agent to make valid edits. It still got stuck.”** This case study asks whether teaching a coding agent to construct tool calls improves what it does after a tool responds. The repository contains research code, recorded measurements, and a CPU reproduction of the public analyses. The Hugging Face article link will be added after publication.

## What happened

| Recorded outcome | Experiment 7B | Experiment 8 v2 | Experiment 9 archive |
| --- | ---: | ---: | ---: |
| Schema-valid edit attempts | 17/26 | 109/109 | 313/313 |
| Applied edit attempts | 9/26 | 18/109 | 8/313 |
| Verified tasks solved | 2/7 | 2/7 | 1/7 |

Experiment 8 v2 supplied every required edit argument and applied its first edit on six of seven tasks. It solved the same two tasks as Experiment 7B. Experiment 7B is a historical baseline with different prompts and tool allowances. The seven reused development tasks support a descriptive comparison. Repeated calls can dominate attempt-level rates.

Experiment 9 logged zero identical nonempty replacements and fewer applied edits. Both matched adapters trained, but the archive contains only one seven-task evaluation. The operator identified it as recovery, and the recorded serving alias was shared by both adapters. The effect of adding recovery history remains unmeasured.

![Historical counts of schema-valid calls, applied edits, and verified solves.](figures/evaluation-chain.png)

On four fixed contexts, V2 proposed a grounded edit after seeing the source and repeated a rejected edit after identical-string feedback. These were single next-action comparisons. The first-token loss ablation was implemented and its training gate was unmet.

![Base and V2 first-token opener probabilities on four frozen histories.](figures/fixed-context-probe.png)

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
| [training/](training/) | LoRA trainer, first-token mask, matched data export, and checksum-pinned Experiment 9 replay code |
| [evaluation/](evaluation/) | Sanitized historical counts and fixed-context probe measurements |
| [analysis/](analysis/) | Metric extraction and checks against committed measurements |
| [figures/](figures/) | Six original blog figures and a regeneration script |
| [tests/](tests/) | Dataset and loss-mask validation |
| [docs/](docs/) | Evidence, reproduction, claim mapping, validation, and publication review |

## Run the CPU checks

From the repository root, use Python 3.10 or newer and Git.

```sh
python3 -B analysis/reproduce.py --check
python3 -B -m unittest discover -s tests -v
```

The [reproduction guide](docs/reproduction.md) gives dataset, figure, training, serving, and evaluation commands, with external inputs and verification limits for each stage.

## Experiment index

| Experiment | Status |
| --- | --- |
| Early baseline and prompt pilot | Qualitative audit and ten-pair pilot recorded. Neither prompt arm solved a task. |
| 7B historical baseline | Evaluated. Seven paired development cases were assembled from two archived runs. |
| 8 v1 | Evaluated. Adapter routing was unverified and this run is outside the main comparison. |
| 8 v2 | Trained and evaluated. The archive records adapter checksums and routing. |
| Fixed-context diagnostic | Eight continuations evaluated on four saved histories. |
| First-token loss ablation | Implemented. The gate required two distinct harmful histories and observed one. No ablation training ran. |
| 9 clean and recovery | Both arms trained. Serving identity in the one archived evaluation remains unresolved. Matched evaluation is incomplete. |
| SFT-as-Context pilot | Feasibility audited. The paired pilot is a proposal. |

## Reproducibility and next steps

Readers can recompute the public metrics and redraw the figures on CPU. Training rows, weights, raw benchmark traces, official task assets, and verifier artifacts remain external. The historical runs have not been independently rerun. Recorded thoughts describe the trace recorder's output. [Evidence and limitations](docs/evidence.md) · [Publication review](docs/publication-safety.md)

The immediate research question is whether the two trained adapters make different decisions on the 15 frozen contexts under matched conditions. Longer-term directions include preserving parent-model capabilities, learning from policy-generated failures, and testing verifier integrity before optimizing against execution rewards.

Thanks to Google DeepMind, the competition organizers, and the maintainers of Requests, HTTPX, Rich, and FastAPI. The study draws on work about developer-patch supervision, failure recovery, and explicit reasoning traces. [Competition](https://www.kaggle.com/competitions/gemma-4-developer-agent) · [From Patches to Trajectories](https://arxiv.org/abs/2605.21996) · [PALADIN](https://arxiv.org/abs/2509.25238) · [Reasoning-Trace Collapse](https://arxiv.org/abs/2605.21127)

[Blog claim-to-artifact map](docs/blog-claims.md) · [Validation report](docs/validation.md) · [Proposed software license](LICENSE)
