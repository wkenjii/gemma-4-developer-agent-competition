"""Check a frozen Gemma 4 completion-only SFT split or train its main LoRA."""

import argparse
import hashlib
from importlib.metadata import version
import json
import math
from pathlib import Path
import re
from types import SimpleNamespace

IGNORE_INDEX = -100
PAD_MULTIPLE = 8
TOOL_CALL_START_ID = 48
TEXT_PROJECTIONS = (
    r"(?:model\.language_model|model)\.layers\.\d+\."
    r"(?:self_attn\.(?:q_proj|k_proj|v_proj|o_proj)|mlp\.(?:gate_proj|up_proj|down_proj))"
)


def require(condition, message):
    if not condition:
        raise ValueError(message)

def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))

def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]

def file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_hashes(directory, files):
    for name, expected in files.items():
        path = directory / name
        require(path.is_file(), f"Required file is missing: {path}")
        require(file_sha256(path) == expected, f"SHA-256 mismatch: {path}")


def checkpoint_plan(data_dir, source):
    plan = read_json(data_dir / "checkpoint_manifest.json")
    require(source.is_dir(), f"Set --model to the local QAT checkpoint directory: {source}")
    weights = source / "model.safetensors"
    require(weights.is_file() and weights.stat().st_size == plan["checkpoint_bytes"],
            f"Expected the complete QAT v2 model.safetensors in {source}")
    return plan


def verify_checkpoint(data_dir, source, plan):
    report = read_json(data_dir / "split_report.json")
    require(all(plan["files_sha256"][name] == digest for name, digest in report["tokenizer_sha256"].items()),
            "Checkpoint identity does not match the frozen tokenizer assets")
    print("Verifying SHA-256 of the QAT checkpoint and tokenizer assets…", flush=True)
    verify_hashes(source, plan["files_sha256"])
    print("Verified the exact QAT v2 checkpoint.", flush=True)


def load_split(directory, max_sequence):
    report = read_json(directory / "split_report.json")
    require(report["format_version"] == 1 and max_sequence > 0
            and max_sequence % PAD_MULTIPLE == 0,
            "Unsupported split format or max sequence length")
    require(set(report["split_files_sha256"]) == {"train.jsonl", "validation.jsonl", "split_manifest.jsonl"},
            "Split report must pin all three JSONL files")
    verify_hashes(directory, report["split_files_sha256"])
    verify_hashes(directory / "tokenizer", report["tokenizer_sha256"])
    generation = read_json(directory / "tokenizer/generation_config.json")
    require(generation["pad_token_id"] == report["pad_token_id"]
            and report["stop_token_id"] in generation["eos_token_id"], "Tokenizer padding or stop token mismatch")
    manifest = read_jsonl(directory / "split_manifest.jsonl")
    membership = {row["id"]: row for row in manifest}
    require(len(membership) == len(manifest), "Duplicate membership ID")
    splits = {split: read_jsonl(directory / f"{split}.jsonl") for split in ("train", "validation")}
    seen = set()
    groups = {}
    for split, rows in splits.items():
        require(bool(rows) and report["counts"][split] == len(rows), f"Invalid count for {split}")
        for row in rows:
            identifier = row["id"]
            meta = membership[identifier]
            group = (meta["repo"], meta["group"])
            require(identifier not in seen and meta["split"] == split and meta["eligibility_status"] == "eligible"
                    and groups.setdefault(group, split) == split, f"Invalid split membership: {identifier}")
            seen.add(identifier)
            input_ids, labels = row["input_ids"], row["labels"]
            prompt = meta["prompt_tokens"]
            require(len(input_ids) == len(labels) == meta["sequence_tokens"] <= max_sequence
                    and all(type(token) is int and 0 <= token < report["vocab_size"] for token in input_ids)
                    and 0 < prompt < len(input_ids) and input_ids[0] == generation["bos_token_id"]
                    and report["pad_token_id"] not in input_ids
                    and labels[:prompt] == [IGNORE_INDEX] * prompt and labels[prompt:] == input_ids[prompt:]
                    and labels[-1] == report["stop_token_id"]
                    and len(labels) - prompt == meta["supervised_tokens"], f"Invalid token mask: {identifier}")
    require(seen == set(membership), "Split must cover every membership row exactly once")
    return splits, report


class CompletionCollator:
    """Right-pad frozen IDs and labels, keeping Gemma's output projection on the useful suffix."""

    def __init__(self, pad_id, max_sequence):
        self.pad_id = pad_id
        self.max_sequence = max_sequence

    def __call__(self, rows):
        import torch

        longest = max(len(row["input_ids"]) for row in rows)
        width = ((longest + PAD_MULTIPLE - 1) // PAD_MULTIPLE) * PAD_MULTIPLE
        require(width <= self.max_sequence, "Padded sequence exceeds max sequence length")
        ids = torch.full((len(rows), width), self.pad_id, dtype=torch.long)
        labels = torch.full_like(ids, IGNORE_INDEX)
        attention = torch.zeros_like(ids)
        first_prediction = width - 1
        for index, row in enumerate(rows):
            end = len(row["input_ids"])
            first_label = next(position for position, label in enumerate(row["labels"]) if label != IGNORE_INDEX)
            first_prediction = min(first_prediction, first_label - 1)
            ids[index, :end] = torch.tensor(row["input_ids"])
            labels[index, :end] = torch.tensor(row["labels"])
            attention[index, :end] = 1
        return {"input_ids": ids, "attention_mask": attention,
                "labels": labels, "logits_to_keep": width - first_prediction}


def completion_loss(outputs, labels, num_items_in_batch=None, *, ablate_first_token=False):
    from torch.nn.functional import cross_entropy

    # Logit at position t predicts label t+1. The model returns a suffix of
    # logits and its final position has no next token in this batch.
    predictions = outputs.logits[:, :-1, :]
    require(0 < predictions.shape[1] <= labels.shape[1] - 1, "Unexpected causal logit shape")
    targets = labels[:, -predictions.shape[1]:].to(predictions.device)
    supervised = targets != IGNORE_INDEX
    count = supervised.sum() if num_items_in_batch is None else num_items_in_batch
    if ablate_first_token:
        # Mask only the first supervised prediction, after Trainer counts labels.
        first = supervised & (supervised.cumsum(dim=1) == 1)
        targets = targets.masked_fill(first, IGNORE_INDEX)
    total = cross_entropy(predictions.transpose(1, 2).float(), targets,
                          ignore_index=IGNORE_INDEX, reduction="sum")
    if hasattr(count, "to"):
        count = count.to(total.device)
    return total / count


def check_first_token_ablation(collator):
    import torch

    sample = [
        {"input_ids": [2, 3, 48, 6, 8], "labels": [-100, -100, 48, 6, 8]},
        {"input_ids": [2, 3, 4, 5, 6, 48, 7, 9, 10],
         "labels": [-100, -100, -100, -100, -100, 48, 7, 9, 10]},
        {"input_ids": [2, 48], "labels": [-100, 48]},
    ]
    batch = collator(sample)
    labels = batch["labels"]
    logits = torch.randn(len(sample), labels.shape[1], 64,
                         generator=torch.Generator().manual_seed(9), requires_grad=True)
    # An accumulation group with two differently cropped microbatches and a short
    # final group. The one-token row also checks a zero-numerator treatment batch.
    for rows in ([0, 1], [2]):
        count = int((labels[rows] != IGNORE_INDEX).sum())
        for ablate in (False, True):
            dense_terms = []
            actual_terms = []
            for index in rows:
                row = sample[index]
                positions = [pos for pos, label in enumerate(row["labels"]) if label != IGNORE_INDEX]
                for pos in positions[int(ablate):]:
                    dense_terms.append(-logits[index, pos - 1].log_softmax(dim=-1)[row["labels"][pos]])
                micro = collator([row])
                width = micro["labels"].shape[1]
                cropped = logits[index:index + 1, :width, :][:, -micro["logits_to_keep"]:, :]
                actual_terms.append(completion_loss(SimpleNamespace(logits=cropped), micro["labels"], count,
                                                    ablate_first_token=ablate))
            expected = sum(dense_terms, logits.sum() * 0) / count
            actual = sum(actual_terms)
            torch.testing.assert_close(actual, expected)
            expected_grad = torch.autograd.grad(expected, logits)[0]
            actual_grad = torch.autograd.grad(actual, logits)[0]
            torch.testing.assert_close(actual_grad, expected_grad)

    sliced = logits[:, -batch["logits_to_keep"]:, :]
    positions = [(i, pos) for i, row in enumerate(sample)
                 for pos, label in enumerate(row["labels"]) if label != IGNORE_INDEX]
    retained = [(i, pos) for i, pos in positions if labels[i, pos - 1] != IGNORE_INDEX]
    expected = sum(-logits[i, pos - 1].log_softmax(dim=-1)[labels[i, pos]]
                   for i, pos in retained) / len(positions)
    actual = completion_loss(SimpleNamespace(logits=sliced), labels, ablate_first_token=True)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(torch.autograd.grad(actual, logits)[0], torch.autograd.grad(expected, logits)[0])
    require(all(labels[i, :len(row["labels"])].tolist() == row["labels"] for i, row in enumerate(sample)),
            "Loss changed the original labels")


def check_collator(splits, collator, report):
    import torch

    for rows in splits.values():
        for start in range(0, len(rows), 4):
            items = rows[start:start + 4]
            batch = collator(items)
            for i, row in enumerate(items):
                n = len(row["input_ids"])
                require(batch["input_ids"][i, :n].tolist() == row["input_ids"]
                        and batch["labels"][i, :n].tolist() == row["labels"]
                        and batch["attention_mask"][i, :n].all().item()
                        and not batch["attention_mask"][i, n:].any().item()
                        and (batch["input_ids"][i, n:] == report["pad_token_id"]).all().item()
                        and (batch["labels"][i, n:] == IGNORE_INDEX).all().item(), "Collation changed a row")
            omitted = batch["labels"][:, :batch["labels"].shape[1] - batch["logits_to_keep"] + 1]
            require((omitted == IGNORE_INDEX).all().item(), "Logit cropping would omit a supervised token")

    sample = [
        {"input_ids": [2, 3, 4, 5, 6], "labels": [-100, -100, 4, 5, 6]},
        {"input_ids": [2, 7, 8], "labels": [-100, -100, 8]},
    ]
    batch = collator(sample)
    labels = batch["labels"]
    logits = torch.randn(2, labels.size(1), 16, generator=torch.Generator().manual_seed(1))
    sliced = logits[:, -batch["logits_to_keep"]:, :]
    from torch.nn.functional import cross_entropy

    dense = cross_entropy(logits[:, :-1, :].transpose(1, 2), labels[:, 1:])
    actual = completion_loss(SimpleNamespace(logits=sliced), labels)
    torch.testing.assert_close(actual, dense)
    # Verify two microbatches normalized by their combined target count.
    total_targets = (labels != IGNORE_INDEX).sum()
    micro = [completion_loss(SimpleNamespace(logits=sliced[i:i + 1]), labels[i:i + 1], total_targets)
             for i in range(len(sample))]
    torch.testing.assert_close(sum(micro), dense)
    check_first_token_ablation(collator)
    print(json.dumps({"status": "passed", "train_rows": len(splits["train"]),
                      "validation_rows": len(splits["validation"]),
                      "checks": ["file_hashes", "membership", "frozen_labels", "padding",
                                 "causal_shift", "token_normalized_accumulation",
                                 "first_token_ablation_dense_loss_and_gradients"]}, indent=2))


def l4_device_map(config):
    text = config["text_config"]
    require(config["model_type"] == "gemma4" and text["num_hidden_layers"] == 60
            and not text.get("hidden_size_per_layer_input") and not text.get("num_kv_shared_layers"),
            "The four-L4 layout is specific to the pinned 31B checkpoint")
    prefix = "model.language_model"
    # GPU 0 also owns the tied vocabulary matrix and the unused vision modules.
    stages = (range(12), range(12, 28), range(28, 44), range(44, 60))
    placement = {f"{prefix}.layers.{layer}": f"cuda:{index}"
                 for index, layers in enumerate(stages) for layer in layers}
    placement.update({
        f"{prefix}.embed_tokens": "cuda:0", f"{prefix}.rotary_emb": "cuda:0",
        f"{prefix}.norm": "cuda:3", "lm_head": "cuda:0",
        "model.vision_tower": "cuda:0", "model.embed_vision": "cuda:0",
    })
    return placement


def load_dequantized_base(source, device_map):
    import torch
    from transformers import AutoModelForCausalLM, CompressedTensorsConfig

    model, evidence = AutoModelForCausalLM.from_pretrained(
        source, local_files_only=True, trust_remote_code=False, use_safetensors=True,
        quantization_config=CompressedTensorsConfig(dequantize=True),
        device_map=device_map, dtype=torch.bfloat16, attn_implementation="sdpa",
        output_loading_info=True,
    )
    require(not evidence.get("missing_keys") and not evidence.get("mismatched_keys")
            and not evidence.get("error_msgs"), f"Incomplete QAT checkpoint load: {evidence}")
    return model


def prepare_l4_dispatch(model, device_map):
    from accelerate.hooks import remove_hook_from_module
    from compressed_tensors.offload import remove_dispatch

    # Decompression converts Accelerate's loading hooks to CT offloading and
    # removes hf_device_map. Keep the dense weights resident on their devices.
    remove_dispatch(model, onload_tensors=False)
    remove_hook_from_module(model, recurse=True)
    for name, device in device_map.items():
        module = model.get_submodule(name)
        require(all(str(param.device) == device for param in module.parameters()),
                f"Unexpected device placement for {name}, expected {device}")
    require({str(param.device) for param in model.parameters()} == set(device_map.values()),
            "Expected the full checkpoint on the four CUDA devices")
    require(model.get_input_embeddings().weight is model.get_output_embeddings().weight,
            "The input embeddings and language-model head must remain tied")


def attach_lora(model, expected_projections, device_type):
    from unittest.mock import patch

    import torch
    from peft import LoraConfig, get_peft_model

    targets = [module for name, module in model.named_modules() if re.fullmatch(TEXT_PROJECTIONS, name)]
    require(len(targets) == expected_projections and all(
        isinstance(module, torch.nn.Linear) and type(module.weight) is torch.nn.Parameter
        and module.weight.dtype == torch.bfloat16
        and module.weight.shape == (module.out_features, module.in_features)
        and module.weight.device.type == device_type
        for module in targets
    ), "Expected every packed decoder projection to be decompressed to a BF16 linear weight")
    model.requires_grad_(False)
    model.config.use_cache = False
    model.config.get_text_config().use_cache = False
    config = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.0, bias="none", task_type="CAUSAL_LM",
        target_modules=TEXT_PROJECTIONS,
    )
    # PEFT 0.19 probes torchao before checking the weight type. Kaggle's older
    # install raises during that probe, even for these verified dense BF16 layers.
    with patch("peft.tuners.lora.torchao.is_torchao_available", return_value=False):
        model = get_peft_model(model, config)
    learnable = [name for name, param in model.named_parameters() if param.requires_grad]
    require(learnable and all(".lora_" in name and re.search(r"\.layers\.\d+\.", name)
                              for name in learnable), "Unexpected trainable parameters")
    return model


def check_adapter_gradients(model, expected_devices):
    import torch

    gradients = {device: [] for device in expected_devices}
    for name, param in model.named_parameters():
        if param.requires_grad:
            require(param.grad is not None, f"Missing adapter gradient for {name}")
            gradients[str(param.device)].append(torch.linalg.vector_norm(param.grad.detach().float()))
    for device, norms in gradients.items():
        require(bool(norms), f"No trainable adapter parameters on {device}")
        norms = torch.stack(norms)
        require(bool(norms.isfinite().all() & norms.ne(0).any()),
                f"Expected finite nonzero adapter gradients on {device}")


def train(args, splits, report, collator):
    import torch

    require(args.model and args.output, "Training requires --model and --output")
    require(args.max_steps == -1 or args.max_steps > 0, "--max-steps must be -1 or positive")
    output = args.output.resolve()
    require(not output.exists(), f"Choose a new output directory: {output}")
    source = args.model.expanduser().resolve()
    plan = checkpoint_plan(args.data_dir, source)
    gpu_count = 4 if args.kaggle_l4 else 1
    require(torch.cuda.device_count() == gpu_count, f"Expected {gpu_count} visible CUDA GPU(s)")
    devices = [torch.cuda.get_device_properties(index) for index in range(gpu_count)]
    for index in range(gpu_count):
        with torch.cuda.device(index):
            require(torch.cuda.is_bf16_supported(including_emulation=False),
                    f"GPU {index} must support native BF16")
    if args.kaggle_l4:
        require(all(device.name.split()[-1] == "L4" and device.total_memory >= 20 * 2**30 for device in devices),
                "Use a Kaggle GPU L4 x4 session with all four cards available")
        device_map = l4_device_map(read_json(source / "config.json"))
    else:
        require(devices[0].total_memory / 2**30 > plan["approx_dense_bf16_weight_gib"],
                f"{devices[0].name} has {devices[0].total_memory / 2**30:.1f} GiB, below the "
                f"{plan['approx_dense_bf16_weight_gib']:.1f} GiB required for BF16 weights alone")
        device_map = {"": 0}
    verify_checkpoint(args.data_dir, source, plan)

    from transformers import Trainer, TrainerCallback, TrainingArguments

    seed = report["seed"]
    torch.manual_seed(seed)
    for index, device in enumerate(devices):
        print(f"GPU {index}: {device.name} ({device.total_memory / 2**30:.1f} GiB)", flush=True)
    print(f"Decompressing the frozen QAT weights from {source} to BF16", flush=True)
    base = load_dequantized_base(source, device_map)
    if args.kaggle_l4:
        prepare_l4_dispatch(base, device_map)
    model = attach_lora(base, plan["packed_projections"], "cuda")
    if args.kaggle_l4:
        from accelerate import dispatch_model

        dispatch_model(base, device_map=device_map, skip_keys=base._skip_keys_device_placement)
    model.print_trainable_parameters()

    effective_batch = 8
    updates = (len(splits["train"]) + effective_batch - 1) // effective_batch
    total = args.max_steps if args.max_steps > 0 else updates
    settings = TrainingArguments(
        output_dir=str(output / "checkpoints"), num_train_epochs=1, max_steps=args.max_steps,
        per_device_train_batch_size=1, per_device_eval_batch_size=1, gradient_accumulation_steps=effective_batch,
        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        learning_rate=1e-4, lr_scheduler_type="cosine", warmup_steps=int(0.05 * total),
        optim="adamw_torch", weight_decay=0.01, bf16=True, eval_strategy="epoch", save_strategy="epoch",
        save_total_limit=2, logging_steps=1, report_to="none", prediction_loss_only=True,
        remove_unused_columns=False, label_names=["labels"], seed=seed, data_seed=seed,
    )
    output.mkdir(parents=True)
    record = {
        "model": str(source), "checkpoint_files_sha256": plan["files_sha256"],
        "deployment_base": plan["deployment_base"], "deployment_adapter_load_test": "pending",
        "base_weight_format": "packed W4A16 CT loaded as frozen BF16",
        "lora_rank": 16, "max_steps": args.max_steps, "max_sequence": args.max_sequence, "seed": seed,
        "first_token_loss_ablated": args.ablate_first_token,
        "validation_objective": "original_full_completion",
        "trainer_sha256": file_sha256(Path(__file__)),
        "split_files_sha256": report["split_files_sha256"], "gpu": devices[0].name,
        "gpu_count": gpu_count, "device_map": device_map,
        "versions": {name: version(name) for name in ("torch", "transformers", "peft", "accelerate", "compressed-tensors")},
    }
    (output / "training_run.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    class CheckFirstUpdate(TrainerCallback):
        def on_pre_optimizer_step(self, args, state, control, model, **kwargs):
            if state.global_step == 0:
                check_adapter_gradients(model, {f"cuda:{index}" for index in range(gpu_count)})
                record["adapter_gradient_check"] = "passed"
                (output / "training_run.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
                print(f"Verified finite nonzero adapter gradients across {gpu_count} GPU(s).", flush=True)

    def training_loss(outputs, labels, num_items_in_batch=None):
        # Keep all validation loss values on the original objective across arms.
        return completion_loss(outputs, labels, num_items_in_batch,
                               ablate_first_token=model.training)

    trainer = Trainer(model=model, args=settings, data_collator=collator,
                      train_dataset=splits["train"], eval_dataset=splits["validation"],
                      compute_loss_func=training_loss if args.ablate_first_token else completion_loss,
                      callbacks=[CheckFirstUpdate()])
    if args.kaggle_l4:
        require(trainer.is_model_parallel and trainer.accelerator.num_processes == 1,
                "Launch this mode with plain Python in one process")
    result = trainer.train()
    require((args.max_steps < 0 or result.global_step == args.max_steps)
            and math.isfinite(result.training_loss), "Training did not complete cleanly")
    trainer.save_metrics("train", result.metrics)
    validation = trainer.evaluate()
    require(math.isfinite(validation["eval_loss"]), "Validation loss is not finite")
    trainer.save_metrics("validation", validation)
    record["optimizer_updates"] = result.global_step
    (output / "training_run.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    adapter = output / "adapters/main_lora"
    model.save_pretrained(adapter, safe_serialization=True)
    print(f"Saved PEFT adapter to {adapter}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Check data, padding, and CPU loss math (default)")
    mode.add_argument("--train", action="store_true", help="Load the checkpoint and run the LoRA training")
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parent / "phase3a")
    parser.add_argument("--max-sequence", type=int, default=3072)
    parser.add_argument("--model", type=Path, help="Path to the exact Gemma 4 31B W4A16 CT v2 checkpoint folder")
    parser.add_argument("--output", type=Path, help="New directory for checkpoints and adapter")
    parser.add_argument("--max-steps", type=int, default=-1, help="Use a positive count for a short training smoke run")
    parser.add_argument("--kaggle-l4", action="store_true", help="Shard the pinned 31B base across four Kaggle L4 GPUs")
    parser.add_argument("--ablate-first-token", action="store_true",
                        help="Remove the first tool-call token's training loss, keeping the original denominator")
    args = parser.parse_args()
    splits, report = load_split(args.data_dir, args.max_sequence)
    if args.ablate_first_token:
        for rows in splits.values():
            require(all(next(label for label in row["labels"] if label != IGNORE_INDEX) == TOOL_CALL_START_ID
                        for row in rows), "Every original target must begin with tool-call token 48")
    collator = CompletionCollator(report["pad_token_id"], args.max_sequence)
    check_collator(splits, collator, report)
    if args.train:
        train(args, splits, report, collator)
    elif args.model:
        source = args.model.expanduser().resolve()
        verify_checkpoint(args.data_dir, source, checkpoint_plan(args.data_dir, source))


if __name__ == "__main__":
    main()
