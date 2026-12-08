"""Check matched epoch order and token denominators with the production Trainer on CPU."""

import argparse
import ast
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
from types import SimpleNamespace


HERE = Path(__file__).resolve().parent
TRAINER_INPUT = "Gemma 4 Synthetic Dataset/train_sft.py"
ARCHIVED_STACK = {
    "torch": "2.10.0+cu128", "transformers": "5.20.2", "accelerate": "1.15.0",
    "peft": "0.19.0", "compressed-tensors": "0.20.1",
}
ARMS = ("clean", "recovery")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def file_sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def json_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def versions():
    installed = {}
    for package in ARCHIVED_STACK:
        try:
            installed[package] = version(package)
        except PackageNotFoundError:
            installed[package] = None
    return installed


def cpu_settings(path, splits, report, directory):
    from transformers import TrainingArguments

    # Use the frozen trainer's argument construction and its seed, update, and
    # effective-batch assignments. These assignments execute without loading a model.
    source = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    function, = [node for node in source.body if isinstance(node, ast.FunctionDef) and node.name == "train"]
    required = ["seed", "effective_batch", "updates", "total", "settings"]
    statements = [node for node in function.body if isinstance(node, ast.Assign) and len(node.targets) == 1
                  and isinstance(node.targets[0], ast.Name) and node.targets[0].id in required]
    require([node.targets[0].id for node in statements] == required, "Production TrainingArguments construction changed")

    def arguments_for_cpu(**kwargs):
        require(kwargs["bf16"] and "use_cpu" not in kwargs, "Production precision or device settings changed")
        return TrainingArguments(**(kwargs | {"bf16": False, "use_cpu": True}))

    scope = dict(TrainingArguments=arguments_for_cpu, args=SimpleNamespace(max_steps=-1),
                 report=report, splits=splits, output=directory)
    exec(compile(ast.Module(body=statements, type_ignores=[]), str(path), "exec"), scope)
    return scope["settings"], scope["effective_batch"], scope["updates"]


def matched_rows(data, freeze):
    clean, recovery = (data[arm][0] for arm in ARMS)
    require(clean["validation"] == recovery["validation"], "The frozen validation tensors differ")
    canonical = []
    counts = []
    derived = {(pair["clean"], pair["recovery"]): pair for pair in freeze["pairs"]}
    seen_derived = set()
    for row_a, row_b in zip(clean["train"], recovery["train"], strict=True):
        labels = [[label for label in row["labels"] if label != -100] for row in (row_a, row_b)]
        require(labels[0] == labels[1], f"Paired target IDs differ for {row_a['id']}")
        if row_a["id"] == row_b["id"]:
            require(row_a == row_b, f"Retained original row differs for {row_a['id']}")
            identifier = row_a["id"]
        else:
            key = (row_a["id"], row_b["id"])
            require(key in derived and key not in seen_derived, f"Unexpected derived row pair: {key}")
            pair = derived[key]
            require(len(labels[0]) == pair["supervised_tokens"]
                    and json_sha(labels[0]) == pair["supervised_suffix_sha256"], f"Frozen suffix mismatch for {key}")
            seen_derived.add(key)
            identifier = pair["pair_id"]
        canonical.append(identifier)
        counts.append(len(labels[0]))
    require(len(seen_derived) == len(derived) == 20 and len(canonical) == len(set(canonical)) == 179
            and sum(counts) == 16525 and json_sha(canonical) == freeze["order_sha256"], "Training identity or order changed")
    return canonical, counts


def record_epoch(arm, data, path, directory, canonical, counts, production, max_sequence):
    import torch
    from accelerate.data_loader import SeedableRandomSampler
    from transformers import Trainer

    class NoForward(torch.nn.Module):
        # Trainer treats the production four-device model as model parallel.
        # This metadata exercises the same logic while the only tensor stays on CPU.
        hf_device_map = {"first": "cuda:0", "second": "cuda:1"}
        loss_type = "ForCausalLM"

        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(1))

        def forward(self, input_ids, attention_mask, labels=None, **kwargs):
            raise RuntimeError("Schedule verification never runs a model forward pass")

    splits, report = data[arm]
    settings, effective_batch, updates = cpu_settings(path, splits, report, directory)
    collator = production["CompletionCollator"](report["pad_token_id"], max_sequence)
    trainer = Trainer(model=NoForward(), args=settings, data_collator=collator, train_dataset=splits["train"],
                      eval_dataset=splits["validation"], compute_loss_func=production["completion_loss"])
    require(settings.use_cpu and settings.device.type == "cpu" and settings.world_size == 1
            and trainer.accelerator.num_processes == 1 and trainer.is_model_parallel and settings.n_gpu == 1
            and trainer._loss_shifts_labels and settings.train_batch_size == 1
            and settings.gradient_accumulation_steps == effective_batch == 8
            and settings.seed == settings.data_seed == 3407,
            "Unexpected device, loss, seed or production batching configuration")

    loader = trainer.get_train_dataloader()
    sampler = loader.get_sampler()
    require(isinstance(sampler, SeedableRandomSampler) and sampler.initial_seed == settings.data_seed,
            "Trainer did not use a SeedableRandomSampler with the frozen data seed")
    epochs, per_epoch, examples, _, total_batch, steps, max_steps = trainer.set_initial_training_values(settings, loader)
    require((epochs, per_epoch, examples, total_batch, steps, max_steps) == (1, updates, 179, 8, 179, updates)
            and updates == 23, "Trainer returned an unexpected epoch schedule")
    loader.set_epoch(0)
    underlying_sampler = getattr(loader.batch_sampler, "batch_sampler", None)
    if hasattr(underlying_sampler, "set_epoch"):
        underlying_sampler.set_epoch(0)
    epoch = iter(loader)

    # Identify rows directly from tensors returned by the unchanged production collator.
    by_input = {tuple(row["input_ids"]): i for i, row in enumerate(splits["train"])}
    require(len(by_input) == len(canonical), f"Training sequences are not uniquely identifiable in {arm}")
    groups = []
    for update in range(updates):
        microbatches = min(effective_batch, steps - update * effective_batch)
        batches, denominator = trainer.get_batch_samples(epoch, microbatches, settings.device)
        require(len(batches) == microbatches and denominator is not None, f"Missing batch or denominator at update {update + 1}")
        indices = []
        target_counts = []
        for batch in batches:
            require(batch["labels"].shape[0] == 1, "Expected one row per microbatch")
            length = int(batch["attention_mask"][0].sum())
            tokens = tuple(batch["input_ids"][0, :length].tolist())
            require(tokens in by_input, "A Trainer microbatch could not be linked to a frozen row")
            index = by_input[tokens]
            frozen_labels = splits["train"][index]["labels"]
            require(batch["labels"][0, :length].tolist() == frozen_labels, "Trainer changed frozen row labels")
            count = int(batch["labels"][0, 1:].ne(production["IGNORE_INDEX"]).sum())
            require(count == counts[index], "Actual shifted target count differs from the frozen row")
            indices.append(index)
            target_counts.append(count)
        require(int(denominator) == sum(target_counts), f"Trainer returned a mismatched denominator for update {update + 1}")
        groups.append({"update": update + 1, "row_indices": indices, "row_ids": [canonical[i] for i in indices],
                       "microbatch_supervised_tokens": target_counts, "denominator": int(denominator)})

    order = [index for group in groups for index in group["row_indices"]]
    expected_order = list(range(len(canonical)))
    require(sorted(order) == expected_order and order != expected_order and next(epoch, None) is None
            and sum(group["denominator"] for group in groups) == sum(counts),
            f"Missing, extra or unshuffled training rows in {arm}")
    return groups, {"sampler": type(sampler).__name__, "seed": int(sampler.initial_seed), "epoch": 0,
                    "microbatch": settings.train_batch_size, "gradient_accumulation_steps": effective_batch,
                    "optimizer_updates": updates, "microbatches": steps, "world_size": settings.world_size}


def main():
    bundled_trainer = HERE / "train_sft.py"
    default_trainer = bundled_trainer if bundled_trainer.is_file() else HERE.parents[1] / TRAINER_INPUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trainer", type=Path, default=default_trainer)
    parser.add_argument("--freeze-root", type=Path, default=HERE)
    parser.add_argument("--output", type=Path, default=HERE / "schedule_check.json")
    parser.add_argument("--require-archived-stack", action="store_true", help="Require the exact archived Kaggle versions")
    parser.add_argument("--expect-schedule-sha256", help="Also compare the observed schedule against a previously recorded digest")
    args = parser.parse_args()
    installed = versions()
    mismatches = {name: {"expected": expected, "observed": installed[name]} for name, expected in ARCHIVED_STACK.items()
                  if installed[name] != expected}
    require(not args.require_archived_stack or not mismatches, f"Archived stack mismatch: {mismatches}")
    freeze_path = args.freeze_root / "training_freeze.json"
    freeze = read_json(freeze_path)
    trainer = args.trainer.resolve()
    trainer_sha = file_sha(trainer)
    require(trainer_sha == freeze["input_files_sha256"][TRAINER_INPUT], "Production trainer hash differs from the training freeze")
    production = runpy.run_path(str(trainer))
    max_sequence = freeze["max_sequence_tokens"]
    data = {}
    for arm in ARMS:
        folder = args.freeze_root / arm
        production["verify_hashes"](folder, freeze["arms"][arm]["files_sha256"])
        data[arm] = production["load_split"](folder, max_sequence)
    canonical, counts = matched_rows(data, freeze)

    with TemporaryDirectory(prefix="day1-schedule-") as directory:
        schedules = {arm: record_epoch(arm, data, trainer, Path(directory) / arm, canonical, counts, production, max_sequence)
                     for arm in ARMS}
        groups, settings = schedules["clean"]
        require(schedules["recovery"] == (groups, settings), "The actual Trainer shuffled schedule or denominators differ")

    schedule_sha = json_sha({"settings": settings, "groups": groups})
    require(args.expect_schedule_sha256 is None or schedule_sha == args.expect_schedule_sha256,
            f"Observed schedule digest differs from the expected digest: {schedule_sha}")
    result = {
        "status": "passed", "check": "Actual Trainer dataloader and get_batch_samples, CPU only",
        "versions": installed, "archived_stack": ARCHIVED_STACK, "archived_stack_exact_match": not mismatches,
        "version_differences": mismatches, "cpu_argument_overrides": {"use_cpu": True, "bf16": False},
        "trainer_sha256": trainer_sha, "training_freeze_sha256": file_sha(freeze_path), "verifier_sha256": file_sha(Path(__file__)),
        "arm_split_report_sha256": {arm: freeze["arms"][arm]["files_sha256"]["split_report.json"] for arm in ARMS},
        "matched_train_rows": len(canonical), "matched_supervised_tokens": sum(counts),
        "schedule_sha256": schedule_sha, "settings": settings, "groups": groups,
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Verified {settings['optimizer_updates']} matched accumulation groups with {sum(counts)} supervised tokens; "
          f"schedule SHA-256 {schedule_sha}")


if __name__ == "__main__":
    main()
