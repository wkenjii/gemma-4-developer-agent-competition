"""Launch one approved arm with the original trainer and a read-only initialization receipt."""
import argparse
import hashlib
import json
from pathlib import Path
import runpy
import sys


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def initial_weights(model):
    import torch

    sha = hashlib.sha256()
    count = 0
    for name, parameter in sorted(model.named_parameters(), key=lambda item: item[0]):
        if not parameter.requires_grad:
            continue
        if "lora_" not in name:
            raise ValueError(f"Unexpected trainable parameter: {name}")
        header = [name, list(parameter.shape), str(parameter.dtype)]
        sha.update((json.dumps(header) + "\n").encode())
        raw = parameter.detach().cpu().contiguous().reshape(-1).view(torch.uint8)
        sha.update(memoryview(raw.numpy()))
        count += 1
    if count == 0:
        raise ValueError("Expected initialized trainable LoRA parameters")
    return {"sha256": sha.hexdigest(), "trainable_tensors": count}


def main():
    from transformers import TrainerCallback, trainer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=("clean", "recovery"), required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--preflight", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    trainer_path = root / "train_sft.py"
    out = args.runs / args.arm
    freeze = json.loads((root / "training_freeze.json").read_text())
    schedule = json.loads((root / "schedule_check.json").read_text())
    preflight = json.loads(args.preflight.read_text())
    trainer_sha = freeze["input_files_sha256"]["Gemma 4 Synthetic Dataset/train_sft.py"]
    if digest(trainer_path) != trainer_sha:
        raise ValueError("Uploaded trainer differs from the frozen source")
    if (preflight["status"] != "passed" or not preflight["archived_stack_exact_match"]
            or preflight["schedule_sha256"] != schedule["schedule_sha256"]
            or preflight["arm_split_report_sha256"] != schedule["arm_split_report_sha256"]
            or preflight["training_freeze_sha256"] != digest(root / "training_freeze.json")):
        raise ValueError("Run the notebook's matched on-host CPU preflight with these inputs first")
    if out.exists():
        raise FileExistsError(f"Choose a fresh output directory. Found {out}")
    baseline_receipt = args.runs / "clean/initial_adapter.json"
    if args.arm == "recovery":
        clean_run = json.loads((args.runs / "clean/training_run.json").read_text())
        if clean_run.get("optimizer_updates") != 23 or clean_run.get("trainer_sha256") != trainer_sha:
            raise ValueError("The matched clean run must finish first")

    class RecordInitialAdapter(TrainerCallback):
        def on_train_begin(self, args, state, control, model, **kwargs):
            if state.global_step != 0:
                raise ValueError("Expected a fresh initialization")
            observed = dict(initial_weights(model), seed=args.seed, trainer_sha256=trainer_sha,
                            training_freeze_sha256=digest(root / "training_freeze.json"),
                            schedule_sha256=preflight["schedule_sha256"])
            if out.name == "recovery" and observed != json.loads(baseline_receipt.read_text()):
                raise ValueError("Initial adapter or matched run identity differs from clean control")
            with (out / "initial_adapter.json").open("x") as stream:
                json.dump(observed, stream, indent=2)
                stream.write("\n")

    # Let the untouched Trainer drive the run. This callback observes parameters
    # once before the first update and never writes to a model, optimizer or batch.
    trainer.DEFAULT_CALLBACKS = [*trainer.DEFAULT_CALLBACKS, RecordInitialAdapter]
    sys.argv = [str(trainer_path), "--train", "--kaggle-l4", "--data-dir", str(root / args.arm),
                "--model", str(args.model), "--output", str(out)]
    runpy.run_path(str(trainer_path), run_name="__main__")


if __name__ == "__main__":
    main()
