"""Regenerate the blog figures from the release's numeric evidence."""

import argparse
import json
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
SCALE = 2
WIDTH = 800
INK = "#171717"
MUTED = "#626262"
BORDER = "#e5e5e5"
TRACK = "#f3f3f3"
GRAY = "#a3adb9"
BLUE = "#487db6"
GREEN = "#218363"
RED = "#c75e60"
BASELINE_LABEL = "Single-agent baseline"
EDIT_SFT_LABEL = "Edit-SFT"
RECOVERY_RUN_LABEL = "Recovery-study run"


class Card:
    def __init__(self, height, title, font):
        self.image = Image.new("RGB", (WIDTH * SCALE, height * SCALE), "white")
        self.draw = ImageDraw.Draw(self.image)
        self.font = font
        self.box((13, 13, WIDTH - 13, height - 13), "white", BORDER, radius=13)
        self.text(28, 31, title, size=20, weight="Medium")

    def box(self, bounds, fill=TRACK, outline=None, radius=7):
        self.draw.rounded_rectangle(
            tuple(round(value * SCALE) for value in bounds),
            radius=round(radius * SCALE), fill=fill, outline=outline, width=SCALE,
        )

    def text(self, x, y, value, size=15, weight="Regular", color=INK, anchor="lt"):
        self.draw.text(
            (round(x * SCALE), round(y * SCALE)), value,
            font=self.font(size, weight), fill=color, anchor=anchor,
        )

    def line(self, x1, y1, x2, y2, color=BORDER):
        self.draw.line(
            tuple(round(value * SCALE) for value in (x1, y1, x2, y2)),
            fill=color, width=SCALE,
        )

    def bar(self, x, y, width, height, fraction, color):
        self.box((x, y, x + width, y + height))
        filled = width * fraction
        if filled >= 1 / SCALE:
            self.box((x, y, x + filled, y + height), color, radius=min(6, filled / 2))

    def arrow(self, x, start_y, end_y):
        self.line(x, start_y, x, end_y, MUTED)
        self.line(x - 4, end_y - 5, x, end_y, MUTED)
        self.line(x + 4, end_y - 5, x, end_y, MUTED)


def evaluation_chain(runs, font):
    card = Card(569, "Historical evaluation on seven development tasks", font)
    groups = [
        ("Schema-valid edit calls", "schema_valid_edits", "edit_attempts"),
        ("Successfully applied edits", "applied_edits", "edit_attempts"),
        ("Verified task resolution", "solved", "tasks"),
    ]
    labels = [(BASELINE_LABEL, GRAY), (EDIT_SFT_LABEL, BLUE), (RECOVERY_RUN_LABEL, GREEN)]
    for group, (title, numerator, denominator) in enumerate(groups):
        y = 80 + group * 145
        card.text(28, y, title, weight="SemiBold")
        for index, ((label, color), run) in enumerate(zip(labels, runs)):
            center = y + 35 + index * 30
            n, den = run[numerator], run[denominator]
            card.text(28, center, label, color=MUTED, anchor="lm")
            card.bar(196, center - 8, 439, 16, n / den, color)
            card.text(772, center, f"{n / den:.1%} ({n}/{den})", size=14, anchor="rm")
    card.text(28, 529, "Historical runs used differing conditions. Task and edit denominators differ.",
              size=13, color=MUTED)
    return card


def supervision_coverage(train_examples, font):
    card = Card(494, "Edit-supervised SFT (Edit-SFT)", font)
    card.text(28, 62, f"{train_examples} examples ending in a source read and edit target.",
              size=14, color=MUTED)
    steps = [
        "Interpret issue", "Localize relevant source", "Read source and construct edit",
        "Interpret result and recover", "Run targeted tests", "Submit patch and terminate",
    ]
    for index, label in enumerate(steps):
        y = 96 + index * 54
        highlighted = index == 2
        card.box((90, y, 710, y + 40), "#e8f5ee" if highlighted else "#fafafa",
                 "#9ec9b2" if highlighted else BORDER)
        card.text(400, y + 20, label, size=16, anchor="mm",
                  weight="SemiBold" if highlighted else "Regular", color=GREEN if highlighted else INK)
        if index < len(steps) - 1:
            card.arrow(400, y + 40, y + 53)
    card.box((29, 432, 40, 443), GREEN, radius=3)
    card.text(49, 430, "Directly supervised transition", size=13, color=MUTED)
    card.box((420, 432, 431, 443), "#ededed", BORDER, radius=3)
    card.text(440, 430, "Outside direct supervision", size=13, color=MUTED)
    card.text(28, 459, "The experiment did not isolate the effect of training coverage.",
              size=12, color=MUTED)
    return card


def v2_overview(baseline, v2, font):
    card = Card(480, "Edit-SFT on seven development tasks", font)
    metrics = [
        (28, 80, "Schema-valid edit attempts", "schema_valid_edits", "edit_attempts", True, GREEN),
        (410, 80, "Tasks with first edit applied", "first_edit_applied_tasks", "tasks", False, INK),
        (28, 183, "Median calls to first source edit",
         "median_prior_calls_to_source_modification", None, True, GREEN),
        (410, 183, "Non-edit calls with edit-only fields",
         "non_edit_calls_with_edit_fields", "non_edit_calls", True, INK),
    ]
    for x, y, label, key, total_key, compare, color in metrics:
        value = f"{v2[key]}/{v2[total_key]}" if total_key else str(v2[key])
        previous = f"{baseline[key]}/{baseline[total_key]}" if total_key else f"{baseline[key]:g}"
        card.text(x, y, label, size=14, color=MUTED)
        card.text(x, y + 25, value, size=31, weight="SemiBold", color=color)
        if compare:
            card.text(x, y + 65, f"{previous} in the single-agent baseline", size=12, color=MUTED)
    for y in (165, 269, 396):
        card.line(28, y, 772, y)
    after, total = v2["tokens_after_first_submission"], v2["total_tokens"]
    card.text(28, 286, "Trace-reported tokens after first submission acknowledgment", weight="SemiBold")
    card.text(772, 311, f"{after / total:.1%}", size=24, weight="SemiBold", color=RED, anchor="rt")
    card.bar(28, 344, 744, 18, after / total, RED)
    card.text(28, 373, f"{after:,} of {total:,} reported prompt and completion tokens.",
              size=13, color=MUTED)
    card.text(28, 413, "Later tool turns with recorded thought", size=13, color=MUTED)
    card.text(28, 434, f"{v2['later_tool_turns_with_recorded_message']}/{v2['later_tool_turns']}",
              size=23, weight="SemiBold")
    card.text(410, 413, "Verified tasks resolved", size=13, color=MUTED)
    card.text(410, 434, f"{v2['solved']}/{v2['tasks']}", size=23, weight="SemiBold")
    return card


def fixed_context(fixtures, font):
    card = Card(680, "Fixed-context policy diagnostic", font)
    card.text(28, 62, "Probability of generating the tool opener as the first token",
              size=14, color=MUTED)
    labels = {
        "initial": ("Initial", "Both searched", MUTED, 2),
        "after_read": ("After source read", "Base reread. Edit-SFT proposed a grounded edit.", GREEN, 3),
        "after_confirmed_submit": ("After confirmed submission", "Both continued acting", MUTED, 3),
        "after_failed_edit": ("After identical-string rejection", "Base reinspected. Edit-SFT repeated the edit.", RED, 2),
    }
    for x, color, label in ((28, GRAY, "Base 31B"), (170, BLUE, EDIT_SFT_LABEL)):
        card.box((x, 93, x + 11, 104), color, radius=3)
        card.text(x + 18, 91, label, size=14, color=MUTED)
    for index, fixture in enumerate(fixtures):
        label, comparison, color, digits = labels[fixture["fixture"]]
        y = 130 + index * 119
        card.text(28, y, label, size=16, weight="SemiBold")
        for row, (arm, bar_color) in enumerate((("base", GRAY), ("v2", BLUE))):
            probability = fixture[arm]["opener_probability_percent"]
            top = y + 31 + row * 25
            formatted = "N/A"
            if probability is not None:
                card.bar(28, top, 645, 13, probability / 100, bar_color)
                precision = 2 if arm == "v2" else digits
                formatted = f"{probability:.{precision}f}%"
            card.text(772, top + 6.5, formatted, size=14, anchor="rm")
        card.text(28, y + 87, comparison, size=14, color=color)
    card.line(28, 606, 772, 606)
    card.text(28, 620, "Eight greedy continuations across four frozen histories.", size=13, color=MUTED)
    card.text(28, 640, "The initial base value fell outside the returned top 20.",
              size=13, color=MUTED)
    return card


def recovery_supervision(training, font):
    card = Card(544, "Failure-conditioned SFT study", font)
    card.text(28, 62, "Both arms use the same target token IDs. The added histories differ.",
              size=14, color=MUTED)
    for x, title in ((28, "Clean-history control"), (412, "Recovery history")):
        card.text(x + 180, 100, title, size=16, weight="SemiBold", anchor="mt")
        card.box((x, 128, x + 360, 186), "#fafafa", BORDER)
        card.text(x + 180, 147, "Task + read_file", size=16, anchor="mt")
        card.text(x + 180, 168, "Source observation", size=13, color=MUTED, anchor="mt")
        card.box((x, 350, x + 360, 410), "#e8f5ee", "#9ec9b2")
        card.text(x + 180, 364, "Bounded reread or corrective edit", weight="SemiBold",
                  color=GREEN, anchor="mt")
        card.text(x + 180, 389, "Identical supervised target token IDs", size=13,
                  color=GREEN, anchor="mt")
    card.arrow(208, 186, 348)
    card.arrow(592, 186, 205)
    card.box((412, 207, 772, 261), "#fcebea", "#edc5c5")
    card.text(592, 217, "Injected failed edit", weight="Medium", color="#963e3e", anchor="mt")
    card.text(592, 238, "old_string == new_string", size=13, color="#963e3e", anchor="mt")
    card.arrow(592, 261, 279)
    card.box((412, 281, 772, 331), "#fff2df", "#ebd2ab")
    card.text(592, 291, "Genuine tool rejection", weight="Medium", color="#885b26", anchor="mt")
    card.text(592, 311, "No changes to apply", size=13, color="#885b26", anchor="mt")
    card.arrow(592, 331, 348)
    card.line(28, 431, 772, 431)
    metrics = ((28, "Training examples per arm", training["examples"]),
               (412, "Supervised tokens per arm", training["supervised_tokens"]))
    for x, label, value in metrics:
        card.text(x, 447, label, size=14, color=MUTED)
        card.text(x, 471, f"{value:,}", size=29, weight="SemiBold")
    card.text(28, 511,
              f"{training['original_examples']} original + {training['added_examples']} additions, "
              f"{training['validation_examples']} validation examples, "
              f"{training['optimizer_updates']} updates per arm.", size=12, color=MUTED)
    return card


def failure_mix(v2, experiment9, font):
    card = Card(703, "The edit failure mix changed", font)
    groups = [
        ("Identical nonempty replacements (argument-level)",
         [(run["equal_nonempty_edit_arguments"], run["edit_attempts"]) for run in (v2, experiment9)]),
        ("Applied edits / all attempts",
         [(run["applied_edits"], run["edit_attempts"]) for run in (v2, experiment9)]),
        ("Applied edits / non-budget attempts",
         [run["applied_per_non_budget_attempt"] for run in (v2, experiment9)]),
    ]
    labels = ((EDIT_SFT_LABEL, GRAY), (RECOVERY_RUN_LABEL, BLUE))
    for index, (title, pairs) in enumerate(groups):
        y = 74 + index * 98
        card.text(28, y, title, size=16, weight="SemiBold")
        for row, ((n, den), (label, color)) in enumerate(zip(pairs, labels)):
            top = y + 28 + row * 27
            card.text(28, top + 8, label, size=14, color=MUTED, anchor="lm")
            card.bar(176, top, 435, 16, n / den, color)
            card.text(772, top + 8, f"{n / den:.1%} ({n}/{den})", size=14, anchor="rm")
    card.line(28, 365, 772, 365)
    card.text(28, 382, "Recovery-study run edit outcomes", size=18, weight="SemiBold")
    total = experiment9["edit_attempts"]
    card.text(28, 410, f"{total} generated edit attempts", size=14, color=MUTED)
    outcomes = [
        ("budget_exhausted", "Tool budget exhausted", GRAY),
        ("missing_span", "Target string not found", RED),
        ("empty_old_string", "Empty old string", "#dca451"),
        ("applied", "Edit applied", GREEN),
        ("ambiguous_span", "Ambiguous target", "#8e75b1"),
    ]
    left = 28
    for index, (key, label, color) in enumerate(outcomes):
        n = experiment9["edit_outcomes"][key]
        right = left + n / total * 744
        card.box((left, 435, right, 459), color, radius=0)
        left = right
        y = 478 + index * 31
        card.box((28, y + 3, 38, y + 13), color, radius=5)
        card.text(49, y, label)
        card.text(677, y, str(n), anchor="rt")
        card.text(772, y, f"{n / total:.1%}", color=MUTED, anchor="rt")
    card.line(28, 635, 772, 635)
    rejected = v2["edit_outcomes"]["identical_old_new"]
    card.text(28, 648, f"Edit-SFT tool-level no-op rejections: {rejected}/{v2['edit_attempts']}.",
              size=12, color=MUTED)
    card.text(28, 666, "The serving digest is unverified. The matched evaluation is incomplete.",
              size=12, color=MUTED)
    return card


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", type=Path, default=ROOT / "analysis" / "metrics.json")
    parser.add_argument("--training", type=Path, default=ROOT / "training" / "historical_runs.json")
    parser.add_argument("--output-dir", type=Path, required=True,
                        help="Directory for regenerated figures")
    fonts = parser.add_mutually_exclusive_group(required=True)
    fonts.add_argument("--inter-dir", type=Path,
                       help="Directory with Inter-Regular.otf, Inter-Medium.otf and Inter-SemiBold.otf")
    fonts.add_argument("--font", type=Path, help="Use a single supplied TrueType or OpenType font")
    args = parser.parse_args()
    if args.output_dir.resolve() == Path(__file__).resolve().parent:
        parser.error("choose an output directory away from the archived figures")

    @lru_cache
    def font(size, weight):
        path = args.font if args.font else args.inter_dir / f"Inter-{weight}.otf"
        return ImageFont.truetype(str(path), size * SCALE)

    metrics = json.loads(args.metrics.read_text(encoding="utf-8"))
    training = json.loads(args.training.read_text(encoding="utf-8"))
    matched = training["experiment_9"]
    matched_figure_values = {
        "examples": matched["counts_per_arm"]["train"],
        "original_examples": matched["baseline_train_rows"],
        "added_examples": matched["derived_train_rows_per_arm"],
        "supervised_tokens": matched["supervised_tokens_per_arm"]["train"],
        "validation_examples": matched["counts_per_arm"]["validation"],
        "optimizer_updates": matched["schedule"]["settings"]["optimizer_updates"],
    }
    history = metrics["historical"]["all_pairs"]
    baseline, v2, experiment9 = (history[key] for key in ("baseline_7b", "experiment_8_v2", "experiment_9"))
    cards = {
        "evaluation-chain": evaluation_chain((baseline, v2, experiment9), font),
        "supervision-coverage": supervision_coverage(training["experiment_8_v2"]["counts"]["train"], font),
        "v2-overview": v2_overview(baseline, v2, font),
        "fixed-context-probe": fixed_context(metrics["fixed_context"]["fixtures"], font),
        "recovery-supervision": recovery_supervision(matched_figure_values, font),
        "failure-mix": failure_mix(v2, experiment9, font),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, card in cards.items():
        card.image.save(args.output_dir / f"{name}.png")


if __name__ == "__main__":
    main()
