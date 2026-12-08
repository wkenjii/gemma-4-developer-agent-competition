"""Offline probes of the same native APIs used by the validation notebook."""

import json
from contextlib import contextmanager


def tool_result(value):
    return json.loads(value) if isinstance(value, str) else value


def gemma_parser(tokenizer):
    from vllm.tool_parsers import ToolParserManager
    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest

    return ToolParserManager.get_tool_parser("gemma4")(tokenizer), ChatCompletionRequest


def parse_edit(parser_api, completion, function):
    parser, request_class = parser_api
    request = request_class(
        model="offline-parser-probe",
        messages=[{"role": "user", "content": "Offline parser validation"}],
    )
    result = parser.extract_tool_calls(completion, request)
    if not result.tools_called or len(result.tool_calls) != 1:
        raise ValueError("Expected exactly one parsed tool call")
    extracted = result.tool_calls[0].function
    arguments = json.loads(extracted.arguments)
    if {"name": extracted.name, "arguments": arguments} != function:
        raise ValueError("Parsed tool name or arguments differ from the generated target")
    return arguments


def workspace_tools():
    from swegemma.context import SwegemmaContext
    from swegemma.sandbox import SubprocessManager
    from swegemma.tools.workspace import make_edit_file, make_read_file

    return SwegemmaContext, SubprocessManager, make_read_file, make_edit_file


@contextmanager
def native_workspace(api, checkout):
    context, sandbox_manager, make_read, make_edit = api
    sandbox = sandbox_manager()
    sandbox_id = sandbox.start()
    try:
        workspace = sandbox.work_dir
        checkout(workspace)
        ctx = context(docker_manager=sandbox, container_id=sandbox_id)
        yield workspace, make_read(ctx), make_edit(ctx)
    finally:
        sandbox.stop(sandbox_id)


def replay_edit(workspace, edit_file, arguments, git, blob):
    result = tool_result(edit_file(**arguments))
    if result["status"] != "ok" or result["occurrences"] != 1 or result["strategy"] != "exact":
        raise ValueError(f"Native edit did not apply one exact replacement: {result}")
    path = arguments["filepath"]
    actual = git(workspace, "hash-object", "--no-filters", "--", path).decode().strip()
    changes = git(workspace, "status", "--porcelain=v1", "-z", "--untracked-files=all")
    if actual != blob or changes != b" M " + path.encode("utf-8") + b"\0":
        raise ValueError("Native edit changed an unexpected path or produced the wrong blob")
    return {"status": "passed", "fixed_blob": actual, "tool_result": result}
