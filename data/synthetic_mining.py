"""Read public Git history and screen changes against exclusion-only tasks."""

from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json
from pathlib import PurePosixPath
import re

from .synthetic_dataset import git, require

SHA = re.compile(r"[0-9a-f]{40}")
HUNK = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
FIX = re.compile(r"\b(?:fix(?:es|ed|ing)?|bug(?:fix)?|correct(?:ly|ed)?|prevent|avoid|regression|"
                 r"wrong|incorrect|broken|crash|raise|fails?|handle|missing|respect|don't|do not|"
                 r"ensure|typo|restore|preserve|honou?r|normalize|reject|validate|skip|"
                 r"strip|ignore|catch|allow|only)\b", re.I)
NON_BEHAVIOR = re.compile(r"\b(?:typo|reformat|type annotation|type hint|type check|mypy|pyright|"
                          r"lint|pre-commit|release notes|changelog|docstring|"
                          r"cve-\d|vulnerability|exploit|security advisory|injection attack)\b|^\s*revert\b", re.I)
MECHANISM = re.compile(r"\s+by\s+(?:using|adding|removing|checking|calling|changing|"
                       r"replacing|setting|passing|moving|catching|returning|updating)\b", re.I)
REFERENCE = re.compile(r"(?:(?:https?://github\.com/)?([\w.-]+/[\w.-]+)(?:/(?:pull|issues)/|#)"
                       r"|(?<![\w/])#)(\d+)\b", re.I)
CONTEXT_WORDS = set("fix fixes fixup fixed when with from that this using into instead error "
                    "issue bug for the and but not does add update support handle don does"
                    .split())


def digest(data):
    return hashlib.sha256(data).hexdigest()


def json_digest(value):
    return digest(json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8"))


@dataclass(frozen=True)
class Hunk:
    old_start: int
    old_count: int
    new_count: int
    changes: tuple[str, ...]


@dataclass(frozen=True)
class FileDiff:
    path: str
    hunks: tuple[Hunk, ...]

    @property
    def changes(self):
        return tuple(line for hunk in self.hunks for line in hunk.changes)


def file_diffs(patch):
    """Parse contextful benchmark diffs and local zero-context Git diffs alike."""
    sections = []
    lines = patch.split("\n")
    position = 0
    while position < len(lines):
        old_header = lines[position]
        position += 1
        if not old_header.startswith("--- ") or position == len(lines):
            continue
        new_header = lines[position]
        if not new_header.startswith("+++ "):
            continue
        position += 1
        old_path = old_header[4:].split("\t")[0]
        new_path = new_header[4:].split("\t")[0]
        path = old_path.removeprefix("a/") if new_path == "/dev/null" else new_path.removeprefix("b/")
        hunks = []
        while position < len(lines) and (header := HUNK.match(lines[position])):
            position += 1
            old_count = 1 if header[2] is None else int(header[2])
            new_count = 1 if header[4] is None else int(header[4])
            old_left, new_left = old_count, new_count
            changes = []
            while old_left or new_left:
                require(position < len(lines), "malformed_unified_diff")
                line = lines[position]
                position += 1
                if line.startswith("\\ "):
                    continue
                require(line[:1] in {" ", "-", "+"}, "malformed_unified_diff")
                old_left -= line[0] != "+"
                new_left -= line[0] != "-"
                require(old_left >= 0 and new_left >= 0, "malformed_unified_diff")
                if line[0] in "+-":
                    changes.append(line[0] + line[1:].rstrip())
            hunks.append(Hunk(int(header[1]), old_count, new_count, tuple(changes)))
            if position < len(lines) and lines[position].startswith("\\ "):
                position += 1
        if hunks:
            sections.append(FileDiff(path, tuple(hunks)))
    return sections


def comparison_lines(changes):
    return tuple(line[0] + line[1:].strip() for line in changes if line[1:].strip())


def patch_fingerprint(changes):
    return json_digest(comparison_lines(changes))


def spacing_fingerprint(changes):
    return json_digest(tuple(re.sub(r"\s+", "", line) for line in comparison_lines(changes)))


def references(text, repo):
    return {(owner.lower() or repo.lower(), int(number)) for owner, number in REFERENCE.findall(text)}


def title_words(text):
    return {word for word in re.findall(r"[a-z][a-z0-9_]{2,}", text.lower())
            if word not in CONTEXT_WORDS}


class Benchmark:
    def __init__(self, path, expected_sha, fixture):
        data = path.read_bytes()
        self.sha = digest(data)
        require(self.sha == expected_sha, "benchmark_manifest_checksum_mismatch")
        self.fixture = fixture
        self.counts = defaultdict(int)
        self.ids = set()
        self.prs = defaultdict(set)
        self.refs = defaultdict(set)
        self.bases = defaultdict(set)
        self.fixes = defaultdict(set)
        self.exact = defaultdict(set)
        self.spacing = defaultdict(set)
        self.hunks = defaultdict(list)
        self.titles = defaultdict(list)
        for line in data.splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            task_id = row["instance_id"]
            repo = row["repo"].lower()
            require(task_id not in self.ids and SHA.fullmatch(row["base_commit"]), "invalid_benchmark_identity")
            self.ids.add(task_id)
            self.counts[repo] += 1
            number = int(task_id.rsplit("_", 1)[-1])
            self.prs[repo, number].add(task_id)
            self.bases[repo, row["base_commit"]].add(task_id)
            for field in ("fix_commit", "commit", "head_commit"):
                if SHA.fullmatch(row.get(field) or ""):
                    self.fixes[repo, row[field]].add(task_id)
            statement = row["problem_statement"]
            title = next((line for line in statement.splitlines() if line.strip()), "")
            self.titles[repo].append((title_words(title), task_id))
            links = re.findall(r"https?://github\.com/[\w.-]+/[\w.-]+/(?:pull|issues)/\d+", statement)
            for key in references(" ".join(links), repo):
                self.refs[key].add(task_id)
            for kind in ("patch", "test_patch"):
                for part in file_diffs(row[kind]):
                    self.exact[patch_fingerprint(part.changes)].add((repo, task_id, kind, part.path))
                    self.spacing[repo, spacing_fingerprint(part.changes)].add(task_id)
                    for hunk in part.hunks:
                        normalized = comparison_lines(hunk.changes)
                        self.hunks[repo, PurePosixPath(part.path).name].append((normalized, task_id))
        if fixture is not None:
            require(fixture["instance_id"] in self.ids, "regression_fixture_missing_from_manifest")

    def identity(self, entry):
        repo = entry["repo"].lower()
        base, fix = entry["base_commit"], entry["fix_commit"]
        if self.fixture is not None and repo == self.fixture["repo"].lower() and fix == self.fixture["fix_commit"]:
            return "engineering_regression_fixture", [self.fixture["instance_id"]]
        if ids := self.fixes.get((repo, fix)):
            return "benchmark_fix_sha", sorted(ids)
        if ids := self.prs.get((repo, entry["pr_number"])):
            return "benchmark_pr", sorted(ids)
        related = set()
        task_links = set()
        for owner, number in entry["references"]:
            related.update(self.prs.get((owner, number), ()))
            task_links.update(self.refs.get((owner, number), ()))
        if related:
            return "benchmark_related_reference", sorted(related)
        if task_links:
            return "possible_related_benchmark_pr", sorted(task_links)
        shared = self.bases.get((repo, base), set()) | self.bases.get((repo, fix), set())
        return ("shared_benchmark_revision", sorted(shared)) if shared else None

    def patches(self, entry, parts):
        repo = entry["repo"].lower()
        possible = set()
        for part in parts:
            rows = self.exact.get(patch_fingerprint(part.changes), ())
            eligible_rows = {task_id for owner, task_id, _, path in rows
                             if owner == repo or (path == part.path and len(part.changes) >= 4)}
            if eligible_rows:
                return "equivalent_benchmark_patch", sorted(eligible_rows)
            possible.update(self.spacing.get((repo, spacing_fingerprint(part.changes)), ()))
            for hunk in part.hunks:
                changes = comparison_lines(hunk.changes)
                for expected, task_id in self.hunks.get((repo, PurePosixPath(part.path).name), ()):
                    shared = set(changes).intersection(expected)
                    informative = {line for line in shared if len(line) >= 12}
                    if (len(informative) >= 2 and len(shared) / max(len(changes), len(expected)) >= 0.55
                            or changes == expected and any(len(line) >= 24 for line in informative)):
                        possible.add(task_id)
        if possible:
            return "possible_benchmark_patch_overlap", sorted(possible)
        words = title_words(entry["title"])
        similar = {task_id for expected, task_id in self.titles[repo]
                   if len(words & expected) >= 4 and len(words & expected) / len(words | expected) >= 0.65}
        return ("similar_benchmark_description", sorted(similar)) if similar else None


QUARANTINE = {"shared_benchmark_revision", "possible_related_benchmark_pr",
              "possible_benchmark_patch_overlap", "similar_benchmark_description"}


def history(repo, name, tip):
    entries = git(repo, "log", "--first-parent", "--format=%x1e%H%x00%P%x00%aI%x00%cI%x00%s%x00%b", tip)
    for chunk in entries.decode("utf-8", errors="replace").split("\x1e"):
        if not chunk.strip():
            continue
        fix, parents, authored, committed, subject, body = chunk.rstrip("\n").split("\0", 5)
        require(SHA.fullmatch(fix), "invalid_git_history")
        title = subject
        merge = re.match(r"Merge pull request #(\d+)\b", subject)
        pr = merge or re.search(r"\(#(\d+)\)\s*$", subject)
        if merge:
            title = next((line.strip() for line in body.splitlines() if line.strip()), "")
        yield {"repo": name, "base_commit": parents.split()[0] if parents else None, "fix_commit": fix,
               "authored_at": authored, "committed_at": committed, "commit_subject": subject, "title": title,
               "pr_number": int(pr[1]) if pr else None, "is_merge": len(parents.split()) > 1,
               "references": sorted(references(subject + "\n" + body, name))}


def merged_references(repo, entry):
    if not entry["is_merge"]:
        return entry["references"]
    scope = f"{entry['base_commit']}..{entry['fix_commit']}"
    messages = git(repo, "log", "--no-merges", "--format=%B", scope).decode("utf-8", errors="replace")
    return sorted(set(entry["references"]) | references(messages, entry["repo"]))


def description(title):
    title = re.sub(r"^[^\w\[]*\[[^\]]+\]\s*", "", title)
    title = re.sub(r"^[^\w\x60]+", "", title).strip()
    require(not re.match(r"^fix(?:es|ed)?\s+(?:the\s+)?(?:issue|bug)?\s*#\d+\b", title, re.I),
            "issue_number_without_symptom")
    title = re.sub(r"\s*\(#\d+\)\s*$", "", title)
    title = re.sub(r"\s+#\d+\s*$", "", title)
    title = re.sub(r"\s+https?://\S+", "", title)
    title = re.sub(r"\b(?:fix|close|resolve)(?:es|s)?\s+#\d+\s*$", "", title, flags=re.I)
    title = MECHANISM.split(title, maxsplit=1)[0].strip(" .:-")
    require(18 <= len(title) <= 180 and len(title_words(title)) >= 2
            and not re.search(r"<\||\|>|\x60{3}|[\x00-\x1f]", title), "unclear_issue_description")
    return "Problem Statement:\n" + title + "."


LICENSE_MARKERS = {
    "Apache-2.0": ("Apache License", "Version 2.0", "LIMITATIONS"),
    "MIT": ("Permission is hereby granted, free of charge", "THE SOFTWARE IS PROVIDED"),
    "BSD-3-Clause": ("Redistribution and use", "Neither the name", "THIS SOFTWARE IS PROVIDED"),
}


def license_evidence(repo, settings, base, fix, pre, post):
    evidence = {}
    for path in settings["license_paths"]:
        old = git(repo, "show", f"{base}:{path}")
        new = git(repo, "show", f"{fix}:{path}")
        require(old == new, "license_or_notice_changed")
        evidence[path] = digest(old)
        if path == settings["license_paths"][0]:
            text = old.decode("utf-8", errors="replace").lower()
            require(all(marker.lower() in text for marker in LICENSE_MARKERS[settings["license"]]),
                    "unverified_historical_license")
    for source in (pre, post):
        identifiers = re.findall(r"(?im)^\s*#\s*SPDX-License-Identifier:\s*(.+)$", source)
        require(all(identifier.strip() == settings["license"] for identifier in identifiers),
                "different_source_license")
    return evidence
