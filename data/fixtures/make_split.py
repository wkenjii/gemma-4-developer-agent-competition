"""Write an original toy split for the trainer's CPU preflight."""

import argparse
from pathlib import Path

from data.synthetic_batch import write_jsonl
from data.synthetic_dataset import write_json
from training.train_sft import file_sha256


def make_split(output):
    output.mkdir()
    tokenizer = output / "tokenizer"
    tokenizer.mkdir()
    generation = tokenizer / "generation_config.json"
    write_json(generation, {"bos_token_id": 2, "pad_token_id": 0, "eos_token_id": [50]})
    membership = []
    specs = {
        "train": [
            ("round-invoice", [2, 12, 13, 48, 20, 21, 50], 3),
            ("sum-quantities", [2, 14, 15, 16, 17, 18, 19, 48, 22, 50], 7),
        ],
        "validation": [("display-cents", [2, 23, 48, 24, 25, 26, 50], 2)],
    }
    for split, examples in specs.items():
        rows = []
        for identifier, tokens, prompt in examples:
            rows.append({"id": identifier, "input_ids": tokens, "labels": [-100] * prompt + tokens[prompt:]})
            membership.append({"id": identifier, "repo": "fixture/invoice", "group": identifier,
                               "split": split, "eligibility_status": "eligible", "prompt_tokens": prompt,
                               "supervised_tokens": len(tokens) - prompt, "sequence_tokens": len(tokens)})
        write_jsonl(output / f"{split}.jsonl", rows)
    write_jsonl(output / "split_manifest.jsonl", membership)
    counts = {split: len(examples) for split, examples in specs.items()}
    write_json(output / "split_report.json", {
        "format_version": 1, "pad_token_id": 0, "stop_token_id": 50, "vocab_size": 64,
        "counts": counts, "by_repo": {"fixture/invoice": counts},
        "supervised_tokens": {split: sum(len(tokens) - prompt for _, tokens, prompt in examples)
                              for split, examples in specs.items()},
        "max_sequence_tokens": max(row["sequence_tokens"] for row in membership),
        "tokenizer_sha256": {generation.name: file_sha256(generation)},
        "split_files_sha256": {path.name: file_sha256(path) for path in sorted(output.glob("*.jsonl"))},
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    make_split(parser.parse_args().output)


if __name__ == "__main__":
    main()
