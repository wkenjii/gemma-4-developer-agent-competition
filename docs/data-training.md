# Data, completion masks, and matched training

## CPU quick start

From the repository root, use Python 3.12 and a CPU-capable PyTorch installation.

```bash
python -B -m unittest discover -s tests -p 'test_training*.py' -v

fixture_dir=$(mktemp -d)
python -B -m data.fixtures.make_split --output "$fixture_dir/split"
python -B training/train_sft.py --check --ablate-first-token \
  --data-dir "$fixture_dir/split" --max-sequence 16
```

The fixture takes no tokenizer, checkpoint, benchmark or network access. The tests cover exact read grounding and replacement, exclusion fingerprint matching, grouping, checksums, and clean/recovery target parity. With PyTorch installed, the preflight also compares cropped causal loss and gradients to a dense reference, with and without ablation, both for a full batch and for separately accumulated microbatches. The data tests can run with the standard library.

## From reviewed Git history to a split

### Earlier corpus review

An earlier audit examined a public SWE training corpus and its trace builders. The edit schema used `path` where the deployment harness used `filepath`. The audit also flagged examples where a visible read did not contain the exact proposed old span, scripted successful test feedback, and possible benchmark overlap. This motivated building demonstrations from actual Git parents and replaying the same read/edit interface used at evaluation. [Upstream reference project](https://github.com/sagarml4949/gemma4-swe-agent) · [Source and rights notes](publication-safety.md#upstream-sources)

### Candidate screening and validation

The historical scan inspected first-parent Git history for bug-fix candidates. It screened revision and PR overlap, compared change fingerprints and related text against an exclusion-only catalog, verified historical license and notice files, and retained small contiguous Python edits. It constructed observations from the parent file and verified that one exact replacement reproduced the fixed blob. Native validation then replayed the read, parsed the target using vLLM's Gemma parser and applied it using the SWE-Gemma workspace tool. A native replay checks edit application; the separate behavioral pilot recorded whether a selected test failed before the change and passed after it. The historical aggregate counts and source digests are in [historical_dataset.json](../data/historical_dataset.json).

The historical exclusion catalog contained 129 published tasks. A Requests multipart change used to check the pipeline overlapped a published task and remained an engineering-only fixture. The screening covered overlap detectable in the supplied catalog.

The public mining entry point accepts revisions already reviewed as ordinary, non-security fixes. To run it with your own inputs, prepare these local assets.

- Local Git checkouts of source you can use, with reviewed commits and their parents present. Give each repository a policy entry keyed by its `owner/repo` name, with `path` relative to the repositories directory, full `tip` SHA, `roots` for package paths, `license` as an SPDX identifier supported by the miner, `license_paths`, and full `reviewed_nonsecurity_commits` SHAs in processing order.
- A local JSONL catalog reserved for exclusions and its SHA-256 in the policy's `tasks_sha256` field. Catalog rows use `instance_id` with a numeric suffix after an underscore, `repo`, `base_commit`, `problem_statement`, `patch` and `test_patch`, and may include a fixed revision. An optional policy `fixture` pins one permanently excluded fixture by repository, fix SHA and instance ID.
- A local model tokenizer with its chat template and generation configuration. The deployment profile is supplied independently and has a `system` message, `tools` that include the read and edit schemas, and `settings.extra_body.chat_template_kwargs`. The historical workflow used its own harness profile.
- For native replay, a Linux environment with compatible SWE-Gemma and vLLM installations. The historical release path used vLLM 0.19.1 and SWE-Gemma 0.2.11. The workflow imports the external parser and workspace APIs.

```bash
python -m data.reviewed_pipeline mine --policy "$policy" \
  --exclusion-manifest "$exclusions" --profile "$profile" \
  --repositories "$local_repos" --tokenizer "$tokenizer" --output "$candidates"

python -m data.reviewed_pipeline native --policy "$policy" \
  --exclusion-manifest "$exclusions" --profile "$profile" \
  --repositories "$local_repos" --tokenizer "$tokenizer" \
  --candidates "$candidates" --output "$native"

python -m data.prepare_sft --candidates "$candidates" --native-dir "$native" \
  --policy "$policy" --tokenizer "$tokenizer" --checkpoint "$checkpoint_manifest" \
  --output "$split"
```

The split export verifies native provenance, keeps related paths and PR/issue groups on one side of the split and stratifies by repository. It accepts an optional `--behavior` receipt. The checkpoint manifest is supplied by the operator and is copied into the split for the trainer's checkpoint verification. It must match the exact model and tokenizer assets used in training. The public repository contains aggregate history and toy fixtures. Historical corpora, source snapshots, profiles, tokenizers, wheels and model weights must be obtained separately under their applicable terms.

## Completion training and the first-token ablation

Edit-supervised SFT (Edit-SFT) embeds the full conversation as context. The optimizer scores the final assistant tool call. The label array uses `-100` for the prompt and padding, and copies the target token IDs into the supervised suffix. The loss shifts predictions by one token and divides the summed cross-entropy by the original supervised token count across the accumulation group.

The Edit-SFT log recorded one epoch and 20 optimizer updates. The rank-16 adapter used alpha 32 and dropout 0. It trained attention projections `q_proj`, `k_proj`, `v_proj`, and `o_proj`, plus MLP projections `gate_proj`, `up_proj`, and `down_proj`. [Historical training settings and receipts](../training/historical_runs.json)

### First-token loss ablation

The active `--ablate-first-token` option masks the first supervised prediction during training and keeps that token in the input and in the original denominator. Later target tokens still condition on the opener and validation uses the original labels. This change would remove 159 direct loss terms from the 15,003 original training terms in the historical Edit-SFT split. The ablation was implemented and checked on CPU. No ablation training result is part of the historical evidence.

The training recipe is pinned to the local Gemma 4 31B W4A16 CT v2 checkpoint family and corresponding checkpoint manifest. [phase3a-requirements.txt](../training/phase3a-requirements.txt) records the historical training dependencies. The trainer records detailed run identity and adapter gradients before exporting the adapter. Production training takes `--train --data-dir "$split" --model "$model_dir" --output "$new_run"`. The historical four-L4 run also used `--kaggle-l4`. Use `--check --model "$model_dir"` with the split to explicitly verify checkpoint bytes on CPU.

## Rebuilding matched training arms

The Failure-conditioned SFT study paired each clean history with a recovery history that included a failed edit attempt and the rejection it produced. Both variants had identical target IDs. Ten training parents each contributed two pairs. In one case, the target reopened a more informative read window. In the other, the target applied an edit already supported by the available read. Each arm retained the original 159 training rows and appended 20, with 16,525 supervised training tokens per arm. Both used the same validation bytes. [historical_runs.json](../training/historical_runs.json) records the counts, hashes, and the historical schedule check. Its recorded schedule digest hashes the schedule contents. The separate source artifact digest hashes the entire schedule report.

Each exported adapter matches the digest of its own update-23 checkpoint. The clean and recovery weight digests differ. The Recovery-study run records the shared serving alias `main_lora` in its traces. The evaluation artifacts lack a serving receipt that binds that alias to one weight digest. [Checkpoint and export digests](../training/historical_runs.json)

### Matched split export

The public [build_matched.py](../training/build_matched.py) takes a verified baseline split and your reviewed pair specifications as JSONL. Each specification has a `pair_id`, a baseline training `parent_id`, a `prefix` of system/user/assistant/tool turns, a `rejection` of assistant/tool turns, a final assistant `completion`, and the `tools` and `chat_template_kwargs` for rendering. Supply histories you have already checked for evidence quality and reviewed before export. The builder uses the same completion renderer, verifies matched target equality, preserves baseline train bytes as a prefix, and emits a `matched_manifest.json` for the new arms.

```bash
python -m training.build_matched --baseline "$split" \
  --reviewed-pairs "$reviewed_pairs" --output "$new_arms"
```

If you already hold the historical frozen assets, the checksum-pinned trainer and original CPU schedule verifier are in [training/frozen_exp9](../training/frozen_exp9). With the archived training dependencies, point the verifier at the directory containing the historical `training_freeze.json`, `clean/` and `recovery/`.

```bash
python training/frozen_exp9/verify_schedule.py --freeze-root "$historical_freeze" \
  --output "$schedule_receipt"
```

The verifier checks the trainer and split hashes, checks pair suffixes and validation equality, then exercises the actual Trainer's sampler and accumulation denominators without loading model weights. Use `--require-archived-stack` only when reproducing that exact hosted stack. For a digest comparison, use the expected schedule digest from the same dependency environment. The archived matched GPU launcher expects the original schedule and freeze files alongside the frozen trainer.

### Held-out decision panel

The unscored panel has 15 frozen contexts from five validation-source groups. Each group contributes a rejection with insufficient evidence, a rejection with sufficient evidence, and a clean editing case. The rubric gives credit for a bounded inspection that resolves a specific uncertainty or a corrective edit supported by the visible read. It also allows a different grounded edit or a targeted check when the response and replay justify it. [Panel counts and source hashes](../training/historical_runs.json)

## Code provenance

| Public path | Workspace source and adaptation |
| --- | --- |
| [synthetic_mining.py](../data/synthetic_mining.py) | `Gemma 4 Synthetic Dataset/synthetic_mining.py`, with package-relative imports and an optional excluded fixture. |
| [synthetic_dataset.py](../data/synthetic_dataset.py), [synthetic_batch.py](../data/synthetic_batch.py) | The same source filenames in `Gemma 4 Synthetic Dataset/`. These carry the data, render and screening functions. The release uses an external tokenizer path and a [reviewed-commit entry point](../data/reviewed_pipeline.py). |
| [native_validation.py](../data/native_validation.py), [synthetic_harness.py](../data/synthetic_harness.py) | Native replay from `Gemma 4 Synthetic Dataset/synthetic_kaggle.py` and parser/workspace helpers from `synthetic_harness.py`. Paths come from the local inputs supplied at runtime. |
| [prepare_sft.py](../data/prepare_sft.py) | `Gemma 4 Synthetic Dataset/prepare_sft.py`, with explicit paths for the native outputs and split assets. |
| [train_sft.py](../training/train_sft.py) | Byte-identical active `Gemma 4 Synthetic Dataset/train_sft.py`, including its first-token toggle. |
| [build_matched.py](../training/build_matched.py) | Adapted pair rendering, arm export, and checks from `Experiment_8_recovery_pilot/day1_frozen/export_training.py`, using externally reviewed pair specifications. |
| [training/frozen_exp9](../training/frozen_exp9) | Byte-identical `train_sft.py`, `verify_schedule.py` and `launch_matched.py` from `Experiment_8_recovery_pilot/day1_frozen/`. |

The release audit ran the CPU preflight on the toy split and the locally available historical Edit-SFT split and both splits from the Failure-conditioned SFT study. The adapted splitter also rebuilt the historical Edit-SFT train, validation, and membership JSONL files byte for byte from the archived inputs. Those checks exercised data integrity, collation and loss math. Native replay and GPU training were outside this release verification.
