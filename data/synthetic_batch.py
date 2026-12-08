"""Build grounded read/edit rows from reviewed Git commits."""

import ast
import json
from pathlib import PurePosixPath

from .synthetic_dataset import (
    build_edit, git,
    read_context, require, tokenize,
)
from .synthetic_mining import (
    description, digest,
    json_digest, license_evidence, patch_fingerprint, spacing_fingerprint,
)

MAX_TOKENS = 32768
MAX_READ_LINES = 150
MAX_READ_CHARS = 10000


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=True, separators=(",", ":")) + "\n")


def tool_call(name, args, identifier):
    return {"role": "assistant", "content": None, "tool_calls": [
        {"id": identifier, "type": "function", "function": {"name": name, "arguments": args}}
    ]}


def read_observation(pre, read_args):
    lines = pre.splitlines()
    start, end = read_args["start_line"], read_args["end_line"]
    require(type(start) is int and type(end) is int and 1 <= start <= end <= len(lines)
            and end - start + 1 <= MAX_READ_LINES, "invalid_read_range")
    content = "\n".join(lines[start - 1:end])
    require(len(content) <= MAX_READ_CHARS, "source_window_exceeds_harness_cap")
    return {"status": "ok", "filepath": read_args["filepath"], "content": content,
            "start_line": start, "end_line": end, "total_lines": len(lines), "is_truncated": False}


def git_source(repo, base, fix, filepath):
    parent, fixed = (git(repo, "ls-tree", sha, "--", filepath).split() for sha in (base, fix))
    require(parent and fixed and parent[0] == fixed[0] and parent[0] in (b"100644", b"100755"),
            "unsupported_file_creation_deletion_or_mode_change")
    pre, post = (git(repo, "show", f"{sha}:{filepath}").decode("utf-8") for sha in (base, fix))
    require("\0" not in pre + post and "\r" not in pre + post, "unsupported_text_encoding")
    return pre, post, parent[2].decode(), fixed[2].decode()


def format_row(metadata, profile, prompt, read_args, observation, edit):
    return {
        "messages": [
            profile["system"], {"role": "user", "content": prompt},
            tool_call("read_file", read_args, "read_1"),
            {"role": "tool", "tool_call_id": "read_1", "content": json.dumps(observation)},
            tool_call("edit_file", edit, "edit_1"),
        ],
        "tools": profile["tools"],
        "chat_template_kwargs": profile["settings"]["extra_body"]["chat_template_kwargs"],
        "metadata": metadata,
    }


def check_row(row, profile, pre, post):
    require(set(row) == {"messages", "tools", "chat_template_kwargs", "metadata"}, "invalid_row_fields")
    messages = row["messages"]
    require(len(messages) == 5 and messages[0] == profile["system"]
            and row["tools"] == profile["tools"]
            and row["chat_template_kwargs"] == profile["settings"]["extra_body"]["chat_template_kwargs"],
            "deployment_profile_mismatch")
    _, read_args = read_context({"messages": messages[:-1]})
    require(set(messages[1]) == {"role", "content"}
            and set(messages[3]) == {"role", "tool_call_id", "content"}, "invalid_conversation_fields")
    observation = json.loads(messages[3]["content"])
    target = messages[-1]
    require(target["role"] == "assistant" and target["content"] is None
            and len(target["tool_calls"]) == 1, "invalid_edit_turn")
    call = target["tool_calls"][0]
    function = call["function"]
    edit = function["arguments"]
    require(target == tool_call("edit_file", edit, "edit_1")
            and messages[2] == tool_call("read_file", read_args, "read_1"), "invalid_tool_call_structure")
    require(set(read_args) == {"filepath", "start_line", "end_line"}
            and set(edit) == {"filepath", "old_string", "new_string", "allow_multiple"}
            and edit["filepath"] == read_args["filepath"] and edit["allow_multiple"] is False,
            "invalid_tool_arguments")
    old, new = edit["old_string"], edit["new_string"]
    require(bool(old) and pre.count(old) == 1, "non_unique_old_string")
    require(pre.replace(old, new, 1) == post and pre != post, "git_postimage_mismatch")

    expected = read_observation(pre, read_args)
    require(set(observation) == set(expected) and observation["status"] == "ok"
            and observation["filepath"] == read_args["filepath"]
            and observation["total_lines"] == expected["total_lines"], "invalid_read_observation")
    start, end = observation["start_line"], observation["end_line"]
    require(type(start) is int and type(end) is int and start == read_args["start_line"]
            and start <= end <= read_args["end_line"]
            and type(observation["is_truncated"]) is bool
            and (end == read_args["end_line"] or observation["is_truncated"]),
            "invalid_observed_line_range")
    actual_text = observation["content"]
    presented = "\n".join(pre.splitlines()[start - 1:end])
    require(len(actual_text) <= MAX_READ_CHARS
            and actual_text in (presented, presented + "\n"),
            "read_observation_not_grounded_in_parent")
    require(old in actual_text, "old_string_missing_from_read")
    return read_args, observation, function


def encode_row(row, profile, pre, post, tokenizer_path, tokenizer):
    _, _, function = check_row(row, profile, pre, post)
    _, tokens, details = tokenize(row, tokenizer_path, tokenizer=tokenizer, max_tokens=MAX_TOKENS)
    target = details["supervised_completion"]
    require(target.startswith("<|tool_call>call:edit_file{")
            and target.endswith("}<tool_call|><|tool_response>")
            and target.count("<|tool_call>") == target.count("<tool_call|>") == 1
            and target.count('<|"|>') == 6, "invalid_gemma_edit_completion")
    prompt_tokens = details["prompt_tokens"]
    require(tokens["labels"][:prompt_tokens] == [-100] * prompt_tokens
            and tokens["labels"][prompt_tokens:] == tokens["input_ids"][prompt_tokens:],
            "invalid_completion_loss_mask")
    return tokens, details, function


def local_patch(repo, entry):
    return git(repo, "diff", "--no-color", "--no-ext-diff", "--no-textconv", "--no-renames",
               "--src-prefix=a/", "--dst-prefix=b/", "-U0", entry["base_commit"], entry["fix_commit"]).decode("utf-8")


def test_path(path):
    return path.suffix == ".py" and (path.name.startswith("test_") or path.name.endswith("_test.py")
                                    or bool({"test", "tests"}.intersection(path.parts[:-1])))


def classify(entry, repo, settings, parts):
    names = git(repo, "diff", "--name-only", "-z", "--no-renames",
                entry["base_commit"], entry["fix_commit"]).decode().split("\0")[:-1]
    changed = [PurePosixPath(path) for path in names]
    ancillary = {"doc", "docs", "documentation", "docs_src", "example", "examples", "benchmarks", "benchmark",
                 "scripts", "tools", "vendor", "_vendor", ".github", "venv", ".venv"}
    sources = [path.as_posix() for path in changed if path.suffix == ".py" and not test_path(path)
               and not ancillary.intersection(path.parts[:-1])]
    require(len(sources) == 1 and sources[0].startswith(tuple(settings["roots"])), "not_one_package_python_file")
    filepath = sources[0]
    matches = [part for part in parts if part.path == filepath]
    require(len(matches) == 1 and len(matches[0].hunks) == 1, "not_one_contiguous_source_hunk")
    part = matches[0]
    hunk = part.hunks[0]
    require(0 < len(part.changes) <= 34 and max(hunk.old_count, hunk.new_count) <= 24,
            "source_edit_too_large")
    return part, [path.as_posix() for path in changed if test_path(path)]


def row_from_commit(repo, settings, entry, part, tests, profile, tokenizer_path, tokenizer):
    base, fix, filepath = entry["base_commit"], entry["fix_commit"], part.path
    pre, post, parent_blob, fixed_blob = git_source(repo, base, fix, filepath)
    require(len(pre) <= 300_000 and len(post) <= 300_000, "source_file_too_large")
    require(ast.dump(ast.parse(pre)) != ast.dump(ast.parse(post)), "mechanical_python_edit")
    license_files = license_evidence(repo, settings, base, fix, pre, post)
    prompt = description(entry["title"])
    require(not any(len(line[1:].strip()) >= 16 and line[1:].strip() in prompt
                    for line in part.changes if line.startswith("+")), "issue_quotes_changed_source")
    hunk = part.hunks[0]
    start = max(1, hunk.old_start - 10)
    end = min(len(pre.splitlines()), hunk.old_start + hunk.old_count + 10)
    read_args = {"filepath": filepath, "start_line": start, "end_line": end}
    observation = read_observation(pre, read_args)
    old, new = build_edit(pre, post, start, end, 0)
    if old not in observation["content"] and old.endswith("\n") and new.endswith("\n"):
        old, new = old[:-1], new[:-1]
    edit = {"filepath": filepath, "old_string": old, "new_string": new, "allow_multiple": False}
    metadata = {
        "id": f"{entry['repo'].lower().replace('/', '__')}--{fix}",
        "repo": entry["repo"], "base_commit": base, "fix_commit": fix, "filepath": filepath,
        "validation_status": "offline_validated", "observation_source": "reconstructed_git_parent",
        "behavioral_verification_status": "not_run", "eligibility_status": "eligible",
    }
    row = format_row(metadata, profile, prompt, read_args, observation, edit)
    tokens, details, _ = encode_row(row, profile, pre, post, tokenizer_path, tokenizer)
    output = {**row, **tokens}
    manifest = {
        **entry, "id": metadata["id"], "filepath": filepath,
        "upstream_commit": f"https://github.com/{entry['repo']}/commit/{fix}",
        "reviewed_upstream_tip": settings["tip"],
        "license": settings["license"], "license_files_sha256": license_files,
        "description_source": "upstream_commit_title", "test_files_changed": tests,
        "parent_blob": parent_blob, "fixed_blob": fixed_blob,
        "patch_fingerprint": patch_fingerprint(part.changes),
        "patch_spacing_fingerprint": spacing_fingerprint(part.changes),
        "candidate_sha256": json_digest(output), "prompt_tokens": details["prompt_tokens"],
        "supervised_tokens": details["supervised_tokens"], "template_hash": details["template_hash"],
        "eligibility_status": metadata["eligibility_status"],
    }
    return output, manifest


def tokenizer_hashes(directory):
    return {path.name: digest(path.read_bytes()) for path in sorted(directory.iterdir()) if path.is_file()}
