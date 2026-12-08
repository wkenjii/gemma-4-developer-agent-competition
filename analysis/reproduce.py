#!/usr/bin/env python3
"""Recompute the reported metrics from the released reduced evidence."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "evaluation"
ARMS = ("baseline_7b", "experiment_8_v2", "experiment_9")
OUTCOMES = (
    "applied",
    "budget_exhausted",
    "missing_span",
    "empty_old_string",
    "ambiguous_span",
    "identical_old_new",
    "missing_required_argument",
)


def load_evidence(name):
    return json.loads((EVIDENCE / name).read_text(encoding="utf-8"))


def aggregate_historical(rows):
    outcomes = Counter()
    equal_nonempty = Counter()
    groups = [group for row in rows for group in row["outcomes"]]
    for group in groups:
        outcome = group["outcome"]
        outcomes[outcome] += group["count"]
        if group["argument_relation"] == "equal_nonempty":
            equal_nonempty[outcome] += group["count"]
    if outcomes.keys() - set(OUTCOMES):
        raise ValueError("Unrecognized edit outcome in the evidence.")
    attempts = sum(outcomes.values())
    source_latencies = [
        row["prior_calls_to_source_modification"] for row in rows
        if row["prior_calls_to_source_modification"] is not None
    ]
    applying = outcomes["applied"]
    logged = sum(row["logged_calls"] for row in rows)
    prompt = sum(row["prompt_tokens"] for row in rows)
    completion = sum(row["completion_tokens"] for row in rows)
    metrics = {
        "tasks": len(rows),
        "solved": sum(row["solved"] for row in rows),
        "edit_attempts": attempts,
        "schema_valid_edits": sum(g["count"] for g in groups if g["schema_valid"]),
        "applied_edits": applying,
        "equal_nonempty_edit_arguments": sum(equal_nonempty.values()),
        "equal_nonempty_argument_outcomes": {outcome: equal_nonempty[outcome] for outcome in OUTCOMES},
        "applied_per_non_budget_attempt": [applying, attempts - outcomes["budget_exhausted"]],
        "edit_outcomes": {outcome: outcomes[outcome] for outcome in OUTCOMES},
        "tasks_attempting_an_edit": sum(row["first_edit_applied"] is not None for row in rows),
        "first_edit_applied_tasks": sum(row["first_edit_applied"] is True for row in rows),
        "tasks_with_source_modification": len(source_latencies),
        "median_prior_calls_to_source_modification": median(source_latencies) if source_latencies else None,
        "logged_calls": logged,
        "charged_calls": sum(row["charged_calls"] for row in rows),
        "non_edit_calls": logged - attempts,
        "non_edit_calls_with_edit_fields": sum(row["non_edit_calls_with_edit_fields"] for row in rows),
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": prompt + completion,
        "tokens_after_first_submission": None,
    }
    if all("tokens_after_first_submission" in row for row in rows):
        for key in (
            "tokens_after_first_submission", "calls_after_first_submission",
            "model_turns", "multi_call_turns", "later_tool_turns",
            "later_tool_turns_with_recorded_message", "submissions_after_first_ack",
            "applied_edits_after_first_ack", "immediate_identical_edit_after_missing_span",
            "same_request_followups_after_missing_span",
        ):
            metrics[key] = sum(row[key] for row in rows)
        metrics["post_submission_token_fraction"] = metrics["tokens_after_first_submission"] / metrics["total_tokens"]
    return metrics


def historical_metrics(data):
    rows = data["rows"]
    pairs = {row["pair"] for row in rows}
    expected = {(pair, arm) for pair in pairs for arm in ARMS}
    if {(row["pair"], row["arm"]) for row in rows} != expected or len(rows) != len(expected):
        raise ValueError("Expected exactly one historical record per pair and arm.")
    omission = data["sensitivity_omission_pair"]
    if omission not in pairs:
        raise ValueError("The sensitivity omission must be an observed pair.")
    return {
        name: {
            arm: aggregate_historical([row for row in rows if row["arm"] == arm and row["pair"] in included])
            for arm in ARMS
        }
        for name, included in (("all_pairs", pairs), ("excluding_submission_loop_pair", pairs - {omission}))
    }


def fixed_context_metrics(data):
    fixtures = {}
    for row in data["records"]:
        arms = fixtures.setdefault(row["fixture"], {})
        if row["arm"] in arms:
            raise ValueError("Duplicate replay record for the same fixture and arm.")
        opener = row["opener_logprob"]
        channel = row["channel_logprob"]
        arms[row["arm"]] = {
            "opener_probability_percent": None if opener is None else round(100 * math.exp(opener), 8),
            "channel_probability_percent": None if channel is None else round(100 * math.exp(channel), 8),
            "first_token_id": row["first_token_id"],
            "action": row["action"],
            "appropriate": row["appropriate"],
        }
    comparisons = {1: "improved", 0: "tie", -1: "regressed"}
    result = []
    for name, arms in fixtures.items():
        if set(arms) != {"base", "v2"}:
            raise ValueError("Expected one base and one V2 observation per fixture.")
        delta = arms["v2"]["appropriate"] - arms["base"]["appropriate"]
        result.append({"fixture": name, **arms, "comparison": comparisons[delta]})
    return {
        "fixtures": result,
        "comparisons": dict(sorted(Counter(row["comparison"] for row in result).items())),
    }


def compute():
    pilot = load_evidence("prompt_pilot.json")
    return {
        "historical": historical_metrics(load_evidence("historical.json")),
        "fixed_context": fixed_context_metrics(load_evidence("fixed_context.json")),
        "prompt_pilot": {
            "paired_tasks": len(pilot),
            **{key: sum(row[key] for row in pilot) for key in pilot[0]},
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="compare the computation with analysis/metrics.json")
    args = parser.parse_args()
    expected = ROOT / "analysis/metrics.json"
    rendered = json.dumps(compute(), indent=2) + "\n"
    if args.check:
        if json.loads(expected.read_text(encoding="utf-8")) != json.loads(rendered):
            parser.exit(1, "Released metrics differ from the computed results.\n")
        print("Released metrics match the reduced evidence.")
    else:
        print(rendered, end="")


if __name__ == "__main__":
    main()
