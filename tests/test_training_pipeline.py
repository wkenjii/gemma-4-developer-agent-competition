import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from data.fixtures.make_split import make_split
from data.prepare_sft import linked_groups
from data.reviewed_pipeline import mine
from data.synthetic_batch import check_row, format_row, read_jsonl, read_observation, tool_call
from data.synthetic_dataset import build_edit, tokenize
from data.synthetic_mining import Benchmark, digest, file_diffs
from training.build_matched import build_pairs, export_arm
from training.train_sft import CompletionCollator, check_loss, load_split, torch


class FixtureTokenizer:
    """Deterministic placeholder for testing masking and pair equality offline."""

    chat_template = "toy"
    prompt_ids = {4: [2, 3, 4], 6: [2, 3, 4, 5, 6, 7]}

    def apply_chat_template(self, messages, *, add_generation_prompt, **kwargs):
        return str(len(messages) if add_generation_prompt else len(messages) - 1) + (
            "P" if add_generation_prompt else "C"
        )

    def encode(self, rendered, *, add_special_tokens):
        return self.prompt_ids[int(rendered[0])] + ([48, 8, 50] if rendered[1] == "C" else [])

    def convert_tokens_to_ids(self, token):
        return 50

    def decode(self, ids, *, skip_special_tokens):
        return "toy target"


class PublicTrainingTests(unittest.TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.split = self.root / "split"
        make_split(self.split)

    def test_grounded_read_and_edit(self):
        parent = "def total(quantity):\n    return quantity + 2\n\n# invoice\n"
        fixed = parent.replace("quantity + 2", "quantity * 2")
        read = {"filepath": "invoice.py", "start_line": 1, "end_line": 4}
        old, new = build_edit(parent, fixed, 1, 4, 0)
        edit = {"filepath": "invoice.py", "old_string": old, "new_string": new, "allow_multiple": False}
        profile = {"system": {"role": "system", "content": "Repair arithmetic."}, "tools": [],
                   "settings": {"extra_body": {"chat_template_kwargs": {}}}}
        observation = read_observation(parent, read)
        row = format_row({}, profile, "Fix the invoice total.", read, observation, edit)
        self.assertEqual(check_row(row, profile, parent, fixed)[2]["arguments"], edit)
        _, tokens, _ = tokenize(row, self.split / "tokenizer", FixtureTokenizer())
        self.assertEqual(tokens, {"input_ids": [2, 3, 4, 48, 8, 50], "labels": [-100, -100, -100, 48, 8, 50]})
        row["messages"][3]["content"] = json.dumps(observation | {"content": "Different file contents."})
        with self.assertRaisesRegex(ValueError, "read_observation_not_grounded"):
            check_row(row, profile, parent, fixed)

    def test_patch_overlap_is_excluded(self):
        patch = (
            "--- a/invoice.py\n+++ b/invoice.py\n@@ -2 +2 @@\n"
            "-    return quantity + 2\n+    return quantity * 2\n"
        )
        manifest = self.root / "exclusions.jsonl"
        row = {"instance_id": "invoice_1", "repo": "fixture/invoice", "base_commit": "a" * 40,
               "problem_statement": "Invoice arithmetic", "patch": patch, "test_patch": ""}
        manifest.write_text(json.dumps(row) + "\n")
        catalog = Benchmark(manifest, digest(manifest.read_bytes()), fixture=None)
        entry = {"repo": "fixture/invoice", "title": "Fix invoice total"}
        self.assertEqual(catalog.patches(entry, file_diffs(patch)),
                         ("equivalent_benchmark_patch", ["invoice_1"]))

    def test_reviewed_mining_exports_only_the_grounded_candidate(self):
        parent = "def total(quantity):\n    return quantity + 2\n\n# invoice\n"
        fixed = parent.replace("quantity + 2", "quantity * 2")
        local_diff = (
            "--- a/src/invoice.py\n+++ b/src/invoice.py\n@@ -2 +2 @@\n"
            "-    return quantity + 2\n+    return quantity * 2\n"
        )
        entry = {"repo": "fixture/invoice", "title": "Fix incorrect total for multiple quantities",
                 "base_commit": "a" * 40, "fix_commit": "b" * 40, "pr_number": None, "references": []}
        settings = {"tip": "c" * 40, "roots": ["src/"], "license": "MIT", "license_paths": ["LICENSE"]}
        exclusion = self.root / "empty.jsonl"
        exclusion.write_text("")
        benchmark = Benchmark(exclusion, digest(b""), fixture=None)
        profile = {
            "system": {"role": "system", "content": "Repair arithmetic."},
            "tools": [],
            "settings": {"extra_body": {"chat_template_kwargs": {}}},
        }
        license_bytes = b"Permission is hereby granted, free of charge. THE SOFTWARE IS PROVIDED."
        output = self.root / "mine"
        output.mkdir()
        tokenizer = FixtureTokenizer()
        tokenizer.decode = lambda *_args, **_kwargs: (
            '<|tool_call>call:edit_file{filepath:<|"|>src/invoice.py<|"|>,'
            'new_string:<|"|>quantity * 2<|"|>,old_string:<|"|>quantity + 2<|"|>}'
            '<tool_call|><|tool_response>'
        )
        with (
            patch("data.reviewed_pipeline.reviewed_entries", return_value=[(self.root, settings, entry)]),
            patch("data.reviewed_pipeline.merged_references", return_value=[]),
            patch("data.reviewed_pipeline.local_patch", return_value=local_diff),
            patch("data.synthetic_batch.git", return_value=b"src/invoice.py\0"),
            patch("data.synthetic_batch.git_source", return_value=(parent, fixed, "parent-blob", "fixed-blob")),
            patch("data.synthetic_mining.git", return_value=license_bytes),
            patch("data.reviewed_pipeline.git", return_value=license_bytes),
        ):
            mine({}, benchmark, profile, self.root, self.split / "tokenizer", tokenizer, output)
        row, = read_jsonl(output / "candidates.jsonl")
        manifest, = read_jsonl(output / "manifest.jsonl")
        self.assertEqual(row["metadata"]["id"], manifest["id"])
        self.assertEqual(row["labels"], [-100, -100, -100, 48, 8, 50])
        self.assertEqual(manifest["fixed_blob"], "fixed-blob")
        exported_license, = (output / "licenses").rglob("*-LICENSE")
        self.assertEqual(exported_license.read_bytes(), license_bytes)

    def test_split_groups_are_linked_transitively(self):
        metadata = [
            {"id": "one", "repo": "fixture/invoice", "filepath": "src/invoice.py", "pr_number": 1, "references": []},
            {"id": "two", "repo": "fixture/invoice", "filepath": "invoice.py", "pr_number": 2, "references": []},
            {"id": "three", "repo": "fixture/invoice", "filepath": "receipt.py", "pr_number": 2, "references": []},
        ]
        groups = linked_groups([(None, row) for row in metadata])
        self.assertEqual(len(groups), 1)
        self.assertEqual(len(next(iter(groups.values()))), 3)

    def test_matched_export(self):
        prefix = [
            {"role": "system", "content": "Work on invoice arithmetic."},
            {"role": "user", "content": "Fix the invoice quantity."},
            tool_call("read_file", {"filepath": "invoice.py"}, "read"),
            {"role": "tool", "tool_call_id": "read", "content": "quantity = 2"},
        ]
        spec = {
            "pair_id": "quantity-pair", "parent_id": "round-invoice",
            "prefix": prefix, "rejection": [
                tool_call("edit_file", {"old_string": "quantity = 2", "new_string": "quantity = 2"}, "edit"),
                {"role": "tool", "tool_call_id": "edit", "content": "Rejected equal strings."},
            ],
            "completion": tool_call("read_file", {"filepath": "invoice.py"}, "reread"),
            "tools": [], "chat_template_kwargs": {},
        }
        _, original = load_split(self.split, 16)
        pairs = build_pairs(self.split, [spec], FixtureTokenizer(), 16)
        clean, recovery = (pairs[0][arm] for arm in ("clean", "recovery"))
        self.assertNotEqual(clean[1]["prompt_tokens"], recovery[1]["prompt_tokens"])
        self.assertEqual(clean[2], recovery[2])
        for arm in ("clean", "recovery"):
            location = self.root / arm
            report = export_arm(self.split, location, original, pairs, 16)
            self.assertEqual(report["counts"], {"train": 3, "validation": 1})
            self.assertTrue((location / "train.jsonl").read_bytes().startswith((self.split / "train.jsonl").read_bytes()))
            self.assertEqual((location / "validation.jsonl").read_bytes(), (self.split / "validation.jsonl").read_bytes())

    def test_split_checksum(self):
        target = self.split / "train.jsonl"
        target.write_bytes(target.read_bytes().replace(b"round", b"reround"))
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            load_split(self.split, 16)

    @unittest.skipIf(torch is None, "PyTorch is required for tensor checks")
    def test_ablation_and_original_denominator(self):
        check_loss(CompletionCollator(0, 16))


if __name__ == "__main__":
    unittest.main()
