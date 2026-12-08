"""Mine and optionally replay pre-reviewed, non-security local source fixes."""

import argparse
import re
from pathlib import Path
from tempfile import TemporaryDirectory

from .native_validation import validate_example
from .synthetic_batch import (
    classify, local_patch, read_jsonl, row_from_commit, tokenizer_hashes, write_jsonl,
)
from .synthetic_dataset import git, load_tokenizer, read_json, require, write_json
from .synthetic_harness import gemma_parser, workspace_tools
from .synthetic_mining import (
    Benchmark, FIX, LICENSE_MARKERS, NON_BEHAVIOR, SHA, file_diffs, history, json_digest, merged_references,
)


def reviewer_inputs(policy, tasks, profile_path):
    benchmark = Benchmark(tasks, policy["tasks_sha256"], policy.get("fixture"))
    profile = read_json(profile_path)
    tool_names = {tool["function"]["name"] for tool in profile["tools"]}
    require(profile["system"]["role"] == "system" and {"read_file", "edit_file"} <= tool_names,
            "Profile needs a system turn and read_file and edit_file schemas")
    return benchmark, profile


def reviewed_entries(policy, repositories):
    for name, settings in policy["repositories"].items():
        require(re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", name)
                and not {".", ".."}.intersection(name.split("/")), "Invalid owner/repository slug")
        repo = (repositories / settings["path"]).resolve()
        require(repo.is_relative_to(repositories.resolve()) and repo.is_dir(), f"Invalid repository: {name}")
        require(settings["license"] in LICENSE_MARKERS and bool(settings["license_paths"])
                and bool(settings["roots"]), f"Missing reviewed license or source roots: {name}")
        tip = settings["tip"]
        approved = settings["reviewed_nonsecurity_commits"]
        require(SHA.fullmatch(tip) and bool(approved) and len(set(approved)) == len(approved)
                and all(SHA.fullmatch(commit) for commit in approved), f"Invalid reviewed revisions: {name}")
        expected = set(approved)
        entries = {entry["fix_commit"]: entry for entry in history(repo, name, tip) if entry["fix_commit"] in expected}
        require(entries.keys() == expected, f"Approved revisions must appear in first-parent history: {name}")
        for revision in approved:
            yield repo, settings, entries[revision]


def mine(policy, benchmark, profile, repositories, tokenizer_path, tokenizer, output):
    rows, manifests = [], []
    fingerprints, whitespace_fingerprints, prompts_and_targets, prs = set(), set(), set(), set()
    for repo, settings, entry in reviewed_entries(policy, repositories):
        require(entry["base_commit"] is not None and FIX.search(entry["title"])
                and not NON_BEHAVIOR.search(entry["title"]), f"Candidate failed title screening: {entry['fix_commit']}")
        entry["references"] = merged_references(repo, entry)
        parts = file_diffs(local_patch(repo, entry))
        overlap = benchmark.identity(entry) or benchmark.patches(entry, parts)
        require(overlap is None, f"Candidate overlaps an exclusion: {entry['fix_commit']}")
        part, tests = classify(entry, repo, settings, parts)
        row, manifest = row_from_commit(repo, settings, entry, part, tests, profile, tokenizer_path, tokenizer)
        exact, spacing = (manifest[key] for key in ("patch_fingerprint", "patch_spacing_fingerprint"))
        pair = json_digest([row["messages"][1], row["messages"][-1]["tool_calls"][0]["function"]])
        pr = (entry["repo"], entry["pr_number"])
        require(exact not in fingerprints and spacing not in whitespace_fingerprints and pair not in prompts_and_targets
                and (pr[1] is None or pr not in prs), f"Duplicate reviewed candidate: {manifest['id']}")
        fingerprints.add(exact)
        whitespace_fingerprints.add(spacing)
        prompts_and_targets.add(pair)
        prs.add(pr)
        rows.append(row)
        manifests.append(manifest)
        for path, sha in manifest["license_files_sha256"].items():
            target = output / "licenses" / entry["repo"].lower() / f"{sha}-{Path(path).name}"
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                target.write_bytes(git(repo, "show", f"{entry['base_commit']}:{path}"))
    require(bool(rows), "Approve at least one reviewed non-security commit")
    write_jsonl(output / "candidates.jsonl", rows)
    write_jsonl(output / "manifest.jsonl", manifests)
    write_json(output / "deployment_profile.json", profile)
    write_json(output / "generation_report.json", {
        "benchmark_sha256": benchmark.sha,
        "tokenizer_sha256": tokenizer_hashes(tokenizer_path),
        "deployment_profile_sha256": json_digest(profile),
        "accepted": len(rows),
    })


def replay(policy, benchmark, profile, repositories, tokenizer_path, tokenizer, candidates, output):
    generation = read_json(candidates / "generation_report.json")
    require(generation["benchmark_sha256"] == benchmark.sha
            and generation["deployment_profile_sha256"] == json_digest(profile)
            and generation["tokenizer_sha256"] == tokenizer_hashes(tokenizer_path),
            "Input assets differ from candidate generation")
    indexed = {(entry["repo"], entry["fix_commit"]): (repo, settings, entry)
               for repo, settings, entry in reviewed_entries(policy, repositories)}
    rows = read_jsonl(candidates / "candidates.jsonl")
    manifests = read_jsonl(candidates / "manifest.jsonl")
    require(len(rows) == len(manifests) == len(indexed) == generation["accepted"], "Candidate count mismatch")
    parser_api, tool_api = gemma_parser(tokenizer), workspace_tools()
    results, reports, seen = [], [], set()
    for row, entry in zip(rows, manifests, strict=True):
        key = (entry["repo"], entry["fix_commit"])
        require(key in indexed and key not in seen, "Native replay requires each approved revision once")
        seen.add(key)
        repo, settings, reviewed = indexed[key]
        revised_references = [list(pair) for pair in merged_references(repo, reviewed)]
        require(all(entry[field] == reviewed[field] for field in ("title", "base_commit", "pr_number"))
                and entry["references"] == revised_references and not NON_BEHAVIOR.search(reviewed["title"])
                and benchmark.identity(entry) is None
                and all(row["metadata"][field] == entry[field] for field in (
                    "id", "repo", "base_commit", "fix_commit", "filepath", "eligibility_status"))
                and json_digest(row) == entry["candidate_sha256"], "Candidate identity changed since mining")
        part, _ = classify(reviewed, repo, settings, file_diffs(local_patch(repo, reviewed)))
        require(part.path == entry["filepath"], "Candidate source path differs from reviewed change")
        report = {"id": entry["id"], "repo": entry["repo"], "eligibility_status": "eligible",
                  "behavioral_verification_status": "not_run"}
        results.append(validate_example(row, entry, repo, settings, profile, tokenizer_path, tokenizer,
                                        benchmark, parser_api, tool_api, report, candidates / "licenses"))
        reports.append(report)
    write_jsonl(output / "validated.jsonl", results)
    write_jsonl(output / "native_reports.jsonl", reports)
    write_json(output / "native_summary.json", {"statuses": {"passed": len(results)}, "exported_eligible": len(results)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("mine", "native"))
    for name in ("policy", "exclusion-manifest", "profile", "repositories", "tokenizer", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--candidates", type=Path, help="Required by native replay")
    args = parser.parse_args()
    require(args.stage == "mine" or args.candidates is not None, "Native replay requires --candidates")
    require(not args.output.exists(), f"Output already exists: {args.output}")
    policy = read_json(args.policy)
    benchmark, profile = reviewer_inputs(policy, args.exclusion_manifest, args.profile)
    tokenizer = load_tokenizer(args.tokenizer)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".pipeline-", dir=args.output.parent) as folder:
        stage = Path(folder) / "result"
        stage.mkdir()
        inputs = (policy, benchmark, profile, args.repositories, args.tokenizer, tokenizer)
        if args.stage == "mine":
            mine(*inputs, stage)
        else:
            replay(*inputs, args.candidates, stage)
        stage.rename(args.output)


if __name__ == "__main__":
    main()
