"""Render exact edits and completion-token masks for reviewed source changes."""

from __future__ import annotations

from copy import deepcopy
from difflib import SequenceMatcher
import hashlib
import json
from pathlib import PurePosixPath
import subprocess


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def git(repo, *args):
    # Mining reads local repositories. Native workspace setup uses a disposable checkout.
    result = subprocess.run(
        ["git", "--no-optional-locks", "--literal-pathspecs", "-C", str(repo), *args],
        capture_output=True,
        timeout=120,
    )
    if result.returncode:
        raise RuntimeError(f"git {args[0]}: {result.stderr.decode(errors='replace').strip()}")
    return result.stdout


def normalize_messages(messages):
    # Adapted from the original tokenizer check and notebook cell 8.
    messages = deepcopy(messages)
    for message in messages:
        for call in message.get("tool_calls") or []:
            function = call["function"]
            if isinstance(function["arguments"], str):
                function["arguments"] = json.loads(function["arguments"])
    return messages


def read_context(capture):
    messages = normalize_messages(capture["messages"])
    require([message["role"] for message in messages] == ["system", "user", "assistant", "tool"],
            "Expected a captured system/user/read/tool prefix")
    require(bool(messages[0]["content"].strip()) and bool(messages[1]["content"].strip()),
            "Captured system and user prompts must be nonempty")
    calls = messages[2]["tool_calls"]
    require(len(calls) == 1 and calls[0]["function"]["name"] == "read_file"
            and calls[0]["id"] == messages[3]["tool_call_id"], "Invalid read call linkage")
    arguments = calls[0]["function"]["arguments"]
    path = arguments["filepath"]
    relative = PurePosixPath(path)
    require(not relative.is_absolute() and relative.as_posix() == path
            and not {"..", ".git"}.intersection(relative.parts) and path != ".",
            "Expected a repository-relative filepath")
    return messages, arguments


def build_edit(pre, post, start, end, context_after):
    pre_lines = pre.splitlines(keepends=True)
    post_lines = post.splitlines(keepends=True)
    regions = [item for item in SequenceMatcher(
        None, pre_lines, post_lines, autojunk=False
    ).get_opcodes() if item[0] != "equal"]
    require(bool(regions), "Selected file has no content changes")
    _, left, _, post_left, _ = regions[0]
    _, _, right, _, post_right = regions[-1]
    require(type(context_after) is int and context_after >= 0, "Edit context must be a nonnegative integer")
    right += context_after
    post_right += context_after
    require(start - 1 <= left <= right <= end, "Changes fall outside the captured read")

    # Expand unchanged context only when needed to obtain a unique match.
    # Like the reference renderer, take exact strings from both Git blobs.
    for pad in range(end - start + 2):
        before = min(pad, left - (start - 1))
        after = min(pad, end - right)
        old = "".join(pre_lines[left - before:right + after])
        new = "".join(post_lines[post_left - before:post_right + after])
        if old and pre.count(old) == 1:
            return old, new
    raise ValueError("Could not find a unique exact edit within the captured read")


def load_tokenizer(tokenizer_path):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True)


def tokenize(row, tokenizer_path, tokenizer=None, max_tokens=None):
    if tokenizer is None:
        tokenizer = load_tokenizer(tokenizer_path)
    messages = row["messages"]
    kwargs = row["chat_template_kwargs"]
    tool_kwargs = {"tools": row["tools"], "tokenize": False, **kwargs}
    prompt = tokenizer.apply_chat_template(messages[:-1], add_generation_prompt=True, **tool_kwargs)
    full = tokenizer.apply_chat_template(messages, add_generation_prompt=False, **tool_kwargs)
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
    full_ids = tokenizer.encode(full, add_special_tokens=False)
    require(full_ids[:len(prompt_ids)] == prompt_ids, "Gemma prompt token prefix mismatch")
    labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids):]
    supervised_ids = full_ids[len(prompt_ids):]
    marker_id = tokenizer.convert_tokens_to_ids("<|tool_response>")
    stop_ids = read_json(tokenizer_path / "generation_config.json")["eos_token_id"]
    if isinstance(stop_ids, int):
        stop_ids = [stop_ids]
    require(bool(supervised_ids) and supervised_ids[-1] == marker_id and marker_id in stop_ids,
            "Target must end with the configured tool-response stop token")
    if max_tokens is not None:
        require(len(full_ids) <= max_tokens, f"sequence_exceeds_context_limit ({len(full_ids)} > {max_tokens})")
        require(not set(supervised_ids[:-1]).intersection(stop_ids), "premature_stop_token_in_target")
    token_data = {"input_ids": full_ids, "labels": labels}
    details = {
        "template_hash": hashlib.sha256(json.dumps(tokenizer.chat_template).encode()).hexdigest(),
        "prompt_tokens": len(prompt_ids),
        "supervised_tokens": len(supervised_ids),
        "supervised_completion": tokenizer.decode(supervised_ids, skip_special_tokens=False),
        "stop_token_id": marker_id,
        "stop_token_ids": stop_ids,
    }
    return tokenizer, token_data, details
