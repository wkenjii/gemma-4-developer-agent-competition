"""Append externally reviewed clean/recovery pairs to a verified Phase 3A split."""

import argparse
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from data.synthetic_batch import read_jsonl
from data.synthetic_dataset import load_tokenizer, require, tokenize, write_json
from data.synthetic_mining import json_digest
from training.train_sft import file_sha256, load_split

ARMS = ("clean", "recovery")


def build_pairs(base, specs, tokenizer, max_sequence):
    baseline = {row["id"]: row for row in read_jsonl(base / "split_manifest.jsonl")}
    known_ids = set(baseline)
    pairs = []
    for spec in specs:
        pair_id, parent_id = (spec[key] for key in ("pair_id", "parent_id"))
        parent = baseline.get(parent_id)
        require(parent is not None and parent["split"] == "train",
                f"Derived rows require a baseline training parent: {parent_id}")
        require(pair_id not in known_ids, f"Duplicate pair ID: {pair_id}")
        known_ids.add(pair_id)
        prefix, rejection, completion = (spec[key] for key in ("prefix", "rejection", "completion"))
        require([message["role"] for message in prefix] == ["system", "user", "assistant", "tool"]
                and [message["role"] for message in rejection] == ["assistant", "tool"]
                and completion["role"] == "assistant", f"Invalid conversation shape: {pair_id}")
        for assistant, tool in (prefix[-2:], rejection):
            calls = assistant["tool_calls"]
            require(len(calls) == 1 and calls[0]["id"] == tool["tool_call_id"],
                    f"Invalid call and observation linkage: {pair_id}")
        pair = {}
        for arm in ARMS:
            identifier = f"{pair_id}-{arm}"
            require(identifier not in known_ids, f"Duplicate derived row ID: {identifier}")
            known_ids.add(identifier)
            extra = rejection if arm == "recovery" else []
            history = {"messages": prefix + extra + [completion], "tools": spec["tools"],
                       "chat_template_kwargs": spec["chat_template_kwargs"]}
            _, tokens, detail = tokenize(history, base / "tokenizer", tokenizer, max_sequence)
            prompt = detail["prompt_tokens"]
            suffix = tokens["labels"][prompt:]
            require(suffix[0] == 48 and suffix[-1] == 50, f"Unexpected tool-call markers: {identifier}")
            metadata = parent | {
                "id": identifier, "parent_id": parent_id, "pair_id": pair_id, "arm": arm,
                "prompt_tokens": prompt, "supervised_tokens": len(suffix), "sequence_tokens": len(tokens["labels"]),
                "behavioral_verification_status": "not_run", "derived_history_sha256": json_digest(history),
                "supervised_suffix_sha256": json_digest(suffix),
            }
            pair[arm] = ({"id": identifier, **tokens}, metadata, suffix)
        require(pair["clean"][2] == pair["recovery"][2], f"Matched target IDs differ: {pair_id}")
        pairs.append(pair)
    require(bool(pairs), "Supply at least one reviewed pair")
    return pairs


def append_rows(source, destination, rows):
    # Retain the baseline bytes, including formatting and order.
    with source.open("rb") as input_file, destination.open("wb") as output_file:
        source_data = input_file.read()
        require(source_data.endswith(b"\n"), f"Baseline JSONL needs a final newline: {source}")
        output_file.write(source_data)
        for row in rows:
            output_file.write((json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8"))


def export_arm(base, directory, original_report, pairs, max_sequence):
    training, membership, _ = zip(*(pair[directory.name] for pair in pairs))
    directory.mkdir()
    append_rows(base / "train.jsonl", directory / "train.jsonl", training)
    append_rows(base / "split_manifest.jsonl", directory / "split_manifest.jsonl", membership)
    shutil.copyfile(base / "validation.jsonl", directory / "validation.jsonl")
    shutil.copytree(base / "tokenizer", directory / "tokenizer")
    if (base / "licenses").is_dir():
        shutil.copytree(base / "licenses", directory / "licenses")
    if (base / "checkpoint_manifest.json").is_file():
        shutil.copyfile(base / "checkpoint_manifest.json", directory / "checkpoint_manifest.json")
    report = deepcopy(original_report)
    report["counts"]["train"] += len(training)
    for repo, count in Counter(row["repo"] for row in membership).items():
        report["by_repo"][repo]["train"] += count
    report["supervised_tokens"]["train"] += sum(row["supervised_tokens"] for row in membership)
    report["max_sequence_tokens"] = max(report["max_sequence_tokens"], *(row["sequence_tokens"] for row in membership))
    report["split_files_sha256"] = {name: file_sha256(directory / name) for name in report["split_files_sha256"]}
    write_json(directory / "split_report.json", report)
    load_split(directory, max_sequence)
    return {"counts": report["counts"], "supervised_tokens": report["supervised_tokens"],
            "files_sha256": {path.relative_to(directory).as_posix(): file_sha256(path)
                             for path in sorted(directory.rglob("*")) if path.is_file()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "reviewed-pairs", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--max-sequence", type=int, default=3072)
    args = parser.parse_args()
    require(not args.output.exists(), f"Output already exists: {args.output}")
    splits, report = load_split(args.baseline, args.max_sequence)
    pairs = build_pairs(args.baseline, read_jsonl(args.reviewed_pairs),
                        load_tokenizer(args.baseline / "tokenizer"), args.max_sequence)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".matched-", dir=args.output.parent) as folder:
        stage = Path(folder) / "matched"
        stage.mkdir()
        arms = {arm: export_arm(args.baseline, stage / arm, report, pairs, args.max_sequence) for arm in ARMS}
        reviewed_ids = [pair["clean"][1]["pair_id"] for pair in pairs]
        write_json(stage / "matched_manifest.json", {
            "reviewed_pairs_sha256": file_sha256(args.reviewed_pairs),
            "order_sha256": json_digest([row["id"] for row in splits["train"]] + reviewed_ids),
            "arms": arms,
        })
        stage.rename(args.output)


if __name__ == "__main__":
    main()
