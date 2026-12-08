"""Freeze a repository-stratified SFT split from the native phase 2B export."""

import argparse
from collections import Counter, defaultdict
import hashlib
import math
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory

from .synthetic_batch import read_jsonl, tokenizer_hashes, write_jsonl
from .synthetic_dataset import read_json, require, write_json
from .native_validation import file_sha
from .synthetic_mining import json_digest

def unique_by_id(rows, identity):
    result = {identity(row): row for row in rows}
    require(len(rows) == len(result), "duplicate_example_id")
    return result


def read_source(candidates, native_dir, behavior_path, policy):
    rows = read_jsonl(native_dir / "validated.jsonl")
    manifests = unique_by_id(read_jsonl(candidates / "manifest.jsonl"), lambda row: row["id"])
    native = unique_by_id(read_jsonl(native_dir / "native_reports.jsonl"), lambda row: row["id"])
    behavior_report = read_json(behavior_path) if behavior_path else {"cases": [], "counts": {}}
    behavior = unique_by_id(behavior_report["cases"], lambda row: row["id"])
    require(Counter(row["status"] for row in behavior.values()) == behavior_report["counts"],
            "behavior_report_count_mismatch")
    ids = {row["metadata"]["id"] for row in rows}
    require(len(ids) == len(rows) and ids == set(manifests) == set(native) and set(behavior) <= ids,
            "input_identity_mismatch")
    require(read_json(native_dir / "native_summary.json") == {
        "statuses": {"passed": len(ids)}, "exported_eligible": len(ids),
    }, "native_summary_mismatch")
    require(all(len({row[key] for row in manifests.values()}) == len(ids)
                for key in ("patch_fingerprint", "patch_spacing_fingerprint")), "duplicate_patch")
    fixture = read_json(policy).get("fixture", {}).get("fix_commit")
    profile = read_json(candidates / "deployment_profile.json")
    rows_and_meta = []
    for row in rows:
        meta = row["metadata"]
        identifier = meta["id"]
        manifest, report = manifests[identifier], native[identifier]
        require(all(meta[key] == manifest[key] for key in ("repo", "fix_commit", "base_commit", "filepath"))
                and meta["fix_commit"] != fixture, f"provenance_or_fixture_mismatch: {identifier}")
        require(meta["validation_status"] == "native_validated"
                and meta["observation_source"] == "native_swegemma_read_file"
                and meta["eligibility_status"] == report["eligibility_status"] == "eligible"
                and report["status"] == "passed"
                and all(report[key]["status"] == "passed" for key in ("native_read", "native_parser", "native_edit"))
                and report["native_edit"]["fixed_blob"] == manifest["fixed_blob"]
                and report["validated_row_sha256"] == json_digest(row),
                f"native_evidence_mismatch: {identifier}")
        require(row["messages"][0] == profile["system"] and row["tools"] == profile["tools"]
                and row["chat_template_kwargs"] == profile["settings"]["extra_body"]["chat_template_kwargs"]
                and row["messages"][-1]["tool_calls"][0]["function"]["name"] == "edit_file",
                f"deployment_profile_mismatch: {identifier}")
        n = report["prompt_tokens"]
        input_ids, labels = row["input_ids"], row["labels"]
        require(0 < n < len(input_ids) and len(input_ids) == len(labels) and input_ids[0] == 2
                and labels[:n] == [-100] * n and labels[n:] == input_ids[n:]
                and labels[-1] == 50 and len(labels) - n == report["supervised_tokens"],
                f"invalid_loss_mask: {identifier}")
        pilot = behavior.get(identifier)
        if pilot and pilot["status"] == "fail_to_pass":
            require(pilot["repo"] == meta["repo"] and pilot["parent"]["status"] == "test_failed"
                    and pilot["edited"]["status"] == "passed", f"behavior_evidence_mismatch: {identifier}")
        behavior_status = pilot["status"] if pilot else "not_run"
        provenance = {**manifest, "prompt_tokens": n, "supervised_tokens": report["supervised_tokens"],
                      "validated_row_sha256": report["validated_row_sha256"],
                      "behavioral_verification_status": behavior_status, "sequence_tokens": len(input_ids)}
        rows_and_meta.append(({"id": identifier, "input_ids": input_ids, "labels": labels}, provenance))
    return rows_and_meta


def linked_groups(entries):
    """Join examples within a repository when they share a source file or PR/issue."""
    parents = {meta["id"]: meta["id"] for _, meta in entries}

    def root(identifier):
        while parents[identifier] != identifier:
            parents[identifier] = parents[parents[identifier]]
            identifier = parents[identifier]
        return identifier

    seen = {}
    for _, meta in entries:
        identifier = meta["id"]
        repo = meta["repo"].lower()
        keys = [("file", meta["filepath"].removeprefix("src/"))]
        keys.extend(("ref", reference) for owner, reference in meta["references"] if owner.lower() == repo)
        if meta["pr_number"] is not None:
            keys.append(("ref", meta["pr_number"]))
        for key in keys:
            parents[root(identifier)] = root(seen.setdefault(key, identifier))
    groups = defaultdict(list)
    for pair in entries:
        groups[root(pair[1]["id"])].append(pair)
    return {min(meta["id"] for _, meta in group): group for group in groups.values()}


def holdout_groups(groups, target, seed, fraction):
    """Prefer the requested count and retain behavioral evidence in validation when possible."""
    order = sorted(groups, key=lambda key: hashlib.sha256(f"{seed}:{key}".encode()).digest())
    states = {(0, 0): ()}
    total = sum(len(group) for group in groups.values())
    behavioral = sum(meta["behavioral_verification_status"] == "fail_to_pass"
                     for group in groups.values() for _, meta in group)
    for key in order:
        group = groups[key]
        count = len(group)
        cases = sum(meta["behavioral_verification_status"] == "fail_to_pass" for _, meta in group)
        for (size, evidence), selected in list(states.items()):
            states.setdefault((size + count, evidence + cases), (*selected, key))
    possible = [(size, evidence) for size, evidence in states if 0 < size < total]
    require(bool(possible), "repository_has_fewer_than_two_independent_groups")
    score = min(possible, key=lambda item: (
        abs(item[0] - target), bool(behavioral and item[1] == 0),
        abs(item[1] - behavioral * fraction), item[0],
    ))
    return frozenset(states[score])


def split_rows(entries, fraction, seed):
    by_repo = defaultdict(list)
    for pair in entries:
        by_repo[pair[1]["repo"]].append(pair)
    quotas = {repo: len(rows) * fraction for repo, rows in by_repo.items()}
    targets = {repo: math.floor(size) for repo, size in quotas.items()}
    extras = round(len(entries) * fraction) - sum(targets.values())
    for repo in sorted(quotas, key=lambda repo: (targets[repo] - quotas[repo], repo))[:extras]:
        targets[repo] += 1

    assignments = {}
    for repo, rows in sorted(by_repo.items()):
        groups = linked_groups(rows)
        heldout = holdout_groups(groups, targets[repo], seed, fraction)
        for key, group in groups.items():
            for _, meta in group:
                assignments[meta["id"]] = ("validation" if key in heldout else "train", key)
    splits = {"train": [], "validation": []}
    manifest = []
    for row, meta in entries:
        split, group = assignments[meta["id"]]
        splits[split].append(row)
        manifest.append({
            key: meta[key] for key in (
                "id", "repo", "filepath", "base_commit", "fix_commit", "upstream_commit",
                "license", "license_files_sha256", "validated_row_sha256", "eligibility_status",
                "patch_fingerprint", "patch_spacing_fingerprint", "pr_number", "references",
                "sequence_tokens", "prompt_tokens", "supervised_tokens", "behavioral_verification_status",
            )
        } | {"split": split, "group": group})
    return splits, manifest, targets


def write_split(output, fraction, seed, behavior, candidates, native_dir, policy, tokenizer, checkpoint):
    require(not output.exists(), f"Output already exists: {output}")
    rows, membership, targets = split_rows(read_source(candidates, native_dir, behavior, policy), fraction, seed)
    expected = read_json(candidates / "generation_report.json")["tokenizer_sha256"]
    require(tokenizer_hashes(tokenizer) == expected, "tokenizer_assets_mismatch")
    require(all(rows.values()), "Both splits must have at least one row")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".sft-split-", dir=output.parent) as directory:
        stage = Path(directory)
        for split, items in rows.items():
            write_jsonl(stage / f"{split}.jsonl", items)
        write_jsonl(stage / "split_manifest.jsonl", membership)
        copytree(tokenizer, stage / "tokenizer")
        copytree(candidates / "licenses", stage / "licenses")
        (stage / "checkpoint_manifest.json").write_bytes(checkpoint.read_bytes())
        report = {
            "format_version": 1, "seed": seed, "requested_validation_fraction": fraction,
            "grouping": "within-repository source path (src/ normalized) and shared PR/issue references",
            "counts": {split: len(items) for split, items in rows.items()},
            "by_repo": {
                repo: {"validation_target": target, **{
                    split: sum(meta["repo"] == repo and meta["split"] == split for meta in membership)
                    for split in rows
                }}
                for repo, target in sorted(targets.items())
            },
            "behavioral_fail_to_pass": {split: sum(meta["split"] == split
                                                   and meta["behavioral_verification_status"] == "fail_to_pass"
                                                   for meta in membership) for split in rows},
            "supervised_tokens": {split: sum(meta["supervised_tokens"] for meta in membership
                                             if meta["split"] == split) for split in rows},
            "max_sequence_tokens": max(meta["sequence_tokens"] for meta in membership),
            "pad_token_id": 0, "stop_token_id": 50, "vocab_size": 262144,
            "tokenizer_sha256": expected,
            "source_sha256": {
                path.name: file_sha(path) for path in (
                    native_dir / "validated.jsonl", native_dir / "native_reports.jsonl",
                    candidates / "manifest.jsonl", candidates / "deployment_profile.json",
                    behavior, policy,
                ) if path is not None
            },
            "split_files_sha256": {path.name: file_sha(path) for path in stage.glob("*.jsonl")},
        }
        write_json(stage / "split_report.json", report)
        stage.rename(output)
    print(f"Train {len(rows['train'])}, validation {len(rows['validation'])}: {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("output", "candidates", "native-dir", "policy", "tokenizer", "checkpoint"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--behavior", type=Path)
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--validation-fraction", type=float, default=0.20)
    args = parser.parse_args()
    require(0 < args.validation_fraction < 1, "Validation fraction must be between 0 and 1")
    write_split(args.output, args.validation_fraction, args.seed, args.behavior,
                args.candidates, args.native_dir, args.policy, args.tokenizer, args.checkpoint)


if __name__ == "__main__":
    main()
