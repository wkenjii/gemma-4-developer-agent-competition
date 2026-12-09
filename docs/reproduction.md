# Reproduction guide

## CPU checks

Run from the repository root with Python 3.10 or newer and Git. The audit used Python 3.12.7 for the PyTorch and Pillow paths.

```sh
python3 -B analysis/reproduce.py --check
python3 -B -m unittest discover -s tests -v
```

The first command recalculates metrics from the released categorical outcomes and replay log probabilities. To produce a new metrics file, run the same command without `--check` and redirect stdout. The test suite uses an original arithmetic fixture. Install a [CPU PyTorch build](https://pytorch.org/get-started/locally/) to enable the tensor test and the training preflight. With that dependency available:

```sh
fixture_dir=$(mktemp -d)
python3 -B -m data.fixtures.make_split --output "$fixture_dir/split"
python3 -B training/train_sft.py --check --ablate-first-token \
  --data-dir "$fixture_dir/split" --max-sequence 16
```

## Redraw the six figures

Install the optional figure dependency and download Inter. Set `inter_dir` to the directory containing its three static OpenType faces `Inter-Regular.otf`, `Inter-Medium.otf`, and `Inter-SemiBold.otf`. The script also accepts `--font` with a local TrueType or OpenType font. [Inter releases](https://github.com/rsms/inter/releases)

```sh
python3 -m pip install Pillow==12.2.0
python3 -B figures/generate_figures.py --inter-dir "$inter_dir" \
  --output-dir outputs/figures
```

The generator redraws six figures from the released metrics and training receipts. The checked-in PNGs are the supplied Substack artwork, which also includes the research roadmap, scaffold comparison, starter architecture audit, and loss equation. The generator output can differ visually from the supplied artwork. The initial release commit preserves the six original blog PNGs byte for byte. [Evaluation metrics](../analysis/metrics.json) · [Training receipts](../training/historical_runs.json) · [Original blog figures](https://github.com/wkenjii/gemma-4-developer-agent-competition/tree/866f081ad76e1a92be2b880ab91e6181223c014398efb6f79b1804fca203525b/figures)

## Build data and train with authorized inputs

The [data and training guide](data-training.md) gives the required schemas, input assets and commands for mining, native validation, grouped split export and paired training construction. The public mining entry point processes reviewed non-security revisions against a user-supplied exclusion catalog. The historical full scan used a broader discovery pool, a competition manifest, pinned source checkouts and hosted native validation.

For a new training run, use the matching Linux CUDA PyTorch stack and install [the recorded requirements](../training/phase3a-requirements.txt). Obtain the checkpoint and tokenizer from their original distribution. The trainer checks the `model.safetensors` file and tokenizer bytes against the checkpoint manifest. Set `split` to the tokenized split directory, `model_dir` to the verified checkpoint, and `new_run` to a new output path.

```sh
python3 training/train_sft.py --check --data-dir "$split" --model "$model_dir"
python3 training/train_sft.py --train --data-dir "$split" \
  --model "$model_dir" --output "$new_run" --kaggle-l4
```

The second command is the GPU fit. `--kaggle-l4` is for the historical four-L4 sharding path. Use this flag only with that topology. The active trainer and the byte-pinned trainer from the Failure-conditioned SFT study are both provided. The [matched replay procedure](data-training.md#rebuilding-matched-training-arms) describes the frozen schedule and external freeze assets.

## Serve and evaluate

Inference and evaluation use the externally distributed competition harness. In a compatible Linux environment, obtain its wheelhouse, model, authorized task catalog and snapshots, then follow the organizer’s documented submission layout. Serving resolves the adapter declared in your submission configuration. Use separate aliases or record the SHA-256 digest of the actual loaded checkpoint together with the session configuration. Capture the verifier result alongside the trace. [Starter notebook and input sources](https://www.kaggle.com/code/ryanholbrook/getting-started-gemma-4-developer-agent/input)

The following command illustrates a single local development case with the external harness. Set the shell variables to your own authorized benign task and local assets. The command invokes the model and verifier and needs the configured model server and the appropriate task runtime.

```sh
swegemma eval --tasks "$tasks" --snapshots-dir "$snapshots" \
  --submission-dir "$submission_dir" --results-dir "$results_dir" \
  --task-id "$task_id" --sandbox docker --concurrency 1
```

This Docker smoke uses the organizer's supported interface. The historical budget and sampler records are in the [experiment index](../experiments/README.md). To run a matched adapter comparison, keep checkout, prompts, budgets, decoding and verifier fixed, record actual served weight digests, and pair results by task. The Fixed-context policy diagnostic uses identical serialized inputs and tool schemas and compares one continuation per arm before any new tools run.

## Release structure and verification boundaries

The release checkout starts from an empty Git history and each original input stays in the research archive. `data/` holds data interfaces and validation, `training/` holds model fitting, and `evaluation/` and `analysis/` hold evidence and its reduction. A reader can inspect metrics without installing the inference or training stack. The active trainer and archived trainer from the Failure-conditioned SFT study remain distinct because replay verifies the archived file checksum.

Public code uses explicit paths for external inputs and new outputs. The selected-release miner and matched exporter use previously reviewed source commits or paired histories. Those entry points are narrower than the historical workflows. The [implementation mapping](data-training.md#code-provenance) records what was preserved or adapted.

Public aggregates omit raw prompts, paths, diffs, task identifiers and verifier payloads. With authorized archives, the source hashes allow identity checks against original records. They cannot substitute for raw artifact review. The [validation report](validation.md) records exactly what ran locally.
