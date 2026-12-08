"""Replay an approved row against the native workspace tools and Gemma parser."""

from copy import deepcopy
import hashlib
import json

from .synthetic_batch import check_row, encode_row, git_source, local_patch
from .synthetic_dataset import git, require
from .synthetic_harness import native_workspace, parse_edit, replay_edit, tool_result
from .synthetic_mining import (
    description, file_diffs, json_digest, license_evidence, patch_fingerprint, spacing_fingerprint,
)


def file_sha(path):
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def checkout(workspace, repo, revision):
    git(workspace, "clone", "--quiet", "--shared", "--no-checkout", "--", str(repo), ".")
    git(workspace, "-c", "core.hooksPath=/dev/null", "-c", "core.autocrlf=false",
        "checkout", "-q", "--detach", revision)


def validate_example(candidate, entry, repo, settings, profile, tokenizer_path, tokenizer, benchmark,
                     parser_api, tool_api, report, licenses_directory):
    report["stage"] = "source_provenance"
    base, fix, filepath = entry["base_commit"], entry["fix_commit"], entry["filepath"]
    require(git(repo, "rev-parse", fix + "^1").decode().strip() == base, "bundled_parent_mismatch")
    git(repo, "merge-base", "--is-ancestor", fix, settings["tip"])
    require(entry["reviewed_upstream_tip"] == settings["tip"] and entry["license"] == settings["license"],
            "candidate_policy_mismatch")
    parts = file_diffs(local_patch(repo, entry))
    overlap = benchmark.patches(entry, parts)
    require(overlap is None, f"candidate_has_benchmark_patch_overlap: {overlap}")
    selected = [part for part in parts if part.path == filepath]
    require(len(selected) == 1 and patch_fingerprint(selected[0].changes) == entry["patch_fingerprint"]
            and spacing_fingerprint(selected[0].changes) == entry["patch_spacing_fingerprint"],
            "bundled_patch_mismatch")
    pre, post, parent_blob, fixed_blob = git_source(repo, base, fix, filepath)
    require((parent_blob, fixed_blob) == (entry["parent_blob"], entry["fixed_blob"]), "bundled_blob_mismatch")
    licenses = license_evidence(repo, settings, base, fix, pre, post)
    require(licenses == entry["license_files_sha256"], "historical_license_mismatch")
    for path, sha in licenses.items():
        notice = licenses_directory / entry["repo"].lower() / f"{sha}-{Path(path).name}"
        require(file_sha(notice) == sha, "packaged_license_notice_mismatch")

    report["stage"] = "offline_revalidation"
    row = deepcopy({key: candidate[key] for key in ("messages", "tools", "chat_template_kwargs", "metadata")})
    require(row["metadata"]["validation_status"] == "offline_validated"
            and row["metadata"]["observation_source"] == "reconstructed_git_parent"
            and row["metadata"]["behavioral_verification_status"] == "not_run"
            and row["messages"][1]["content"] == description(entry["title"]), "unexpected_candidate_metadata")
    read_args, reconstructed, _ = check_row(row, profile, pre, post)
    tokens, details, function = encode_row(row, profile, pre, post, tokenizer_path, tokenizer)
    require(all(candidate[key] == value for key, value in tokens.items())
            and details["template_hash"] == entry["template_hash"]
            and details["prompt_tokens"] == entry["prompt_tokens"]
            and details["supervised_tokens"] == entry["supervised_tokens"],
            "offline_tokenization_not_reproduced_in_linux")
    report["offline_revalidation"] = "passed"

    report["stage"] = "native_read"
    with native_workspace(tool_api, lambda work: checkout(work, repo, base)) as (work, read_file, edit_file):
        actual = tool_result(read_file(**read_args))
        native_content = json.dumps(actual)
        regenerated = native_content != row["messages"][3]["content"]
        if regenerated:
            row["messages"][3]["content"] = native_content
            tokens, details, function = encode_row(row, profile, pre, post, tokenizer_path, tokenizer)
        report["native_read"] = {"status": "passed", "regenerated": regenerated,
                                 "start_line": actual["start_line"], "end_line": actual["end_line"],
                                 "observation_sha256": json_digest(actual),
                                 "reconstructed_sha256": json_digest(reconstructed)}
        report["stage"] = "native_parser"
        parsed = parse_edit(parser_api, details["supervised_completion"], function)
        report["native_parser"] = {"status": "passed", "tool": function["name"]}
        report["stage"] = "native_edit"
        edited = replay_edit(work, edit_file, parsed, git, fixed_blob)
        report["native_edit"] = {"status": "passed", "fixed_blob": edited["fixed_blob"],
                                 "strategy": edited["tool_result"]["strategy"]}

    row["metadata"].update(validation_status="native_validated", observation_source="native_swegemma_read_file")
    report["prompt_tokens"] = details["prompt_tokens"]
    report["supervised_tokens"] = details["supervised_tokens"]
    report.update(status="passed", stage="complete", validated_row_sha256=json_digest({**row, **tokens}))
    return {**row, **tokens}
