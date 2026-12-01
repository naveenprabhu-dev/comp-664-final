"""
COMP 664 final project: metrics for the standard vs swap-augmented pairwise judges.

Reads the prediction JSONLs Aleem produced (one file per judge per dataset) and computes:
  - preference accuracy (canonical order, swapped order, and the average of both)
  - swap consistency (same answer picked in both orders)
  - robust accuracy (correct in BOTH orders)
  - first-position rate (how often the judge picks whatever answer is shown first)
  - permutation-averaged accuracy (average the probabilities from both orders, then decide)
Each metric gets a 95% bootstrap confidence interval, and the swap-minus-standard
difference gets a paired bootstrap interval.

Breakdowns: HelpSteer2 validation, LLMBar Natural, LLMBar Adversarial (all), and each
adversarial sub-type. On HelpSteer2 it also analyzes whether inconsistency is associated
with the preference margin (1/2/3) or the response length difference.

Usage (from the repo root, with the prediction JSONLs in data/predictions/):
  python scripts/compute_metrics.py --pred-dir data/predictions --hs2-val data/predictions/helpsteer2_validation.jsonl --out-dir results/metrics
"""

import argparse
import csv
import glob
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


JUDGES = ["standard", "swap"]
JUDGE_NAMES = {"standard": "Standard judge", "swap": "Swap-augmented judge"}
N_BOOTSTRAP = 2000
SEED = 664


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def read_jsonl(path):
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def find_file(pred_dir, judge, dataset):
    # Files look like standard_helpsteer2_20261126_013507_402484.jsonl
    matches = sorted(glob.glob(os.path.join(pred_dir, judge + "_" + dataset + "*.jsonl")))
    if len(matches) == 0:
        raise FileNotFoundError("No file for " + judge + " / " + dataset + " in " + pred_dir)
    # If there are several runs, use the newest (timestamps sort correctly)
    return matches[-1]


def to_example(row):
    """
    Turn one prediction row into the handful of fields the metrics need.

    Label convention in the files: 0 = response A is better, 1 = response B is better.
    Canonical order shows A first. Swapped order shows B first, so a swapped
    predicted_label of 0 means the judge picked B. The file already gives us
    swapped.prediction_in_original_order, which maps that back to A/B.
    """
    gold = row["gold_label"]
    pred_canonical = row["canonical"]["predicted_label"]
    pred_swapped = row["swapped"]["prediction_in_original_order"]

    # Which SLOT (first or second shown) did the judge pick in each order?
    slot_canonical = row["canonical"]["predicted_label"]
    slot_swapped = row["swapped"]["predicted_label"]

    # Permutation averaging: P(A is better) averaged over both orders.
    # Canonical: A is in slot 0. Swapped: A is in slot 1.
    prob_a_canonical = row["canonical"]["probabilities"][0]
    prob_a_swapped = row["swapped"]["probabilities"][1]
    prob_a_avg = (prob_a_canonical + prob_a_swapped) / 2.0
    if prob_a_avg >= 0.5:
        pred_averaged = 0
    else:
        pred_averaged = 1

    example = {
        "example_id": row["example_id"],
        "subset": row["subset"],
        "gold": gold,
        "pred_canonical": pred_canonical,
        "pred_swapped": pred_swapped,
        "pred_averaged": pred_averaged,
        "correct_canonical": int(pred_canonical == gold),
        "correct_swapped": int(pred_swapped == gold),
        "correct_averaged": int(pred_averaged == gold),
        "consistent": int(pred_canonical == pred_swapped),
        "robust": int(pred_canonical == gold and pred_swapped == gold),
        "first_canonical": int(slot_canonical == 0),
        "first_swapped": int(slot_swapped == 0),
        "truncated": int(any(row["truncated"].values())),
    }
    return example


def load_judge(pred_dir, judge, dataset):
    path = find_file(pred_dir, judge, dataset)
    rows = read_jsonl(path)
    examples = []
    for row in rows:
        examples.append(to_example(row))
    print("Loaded " + str(len(examples)) + " examples from " + os.path.basename(path))
    return examples


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

METRICS = [
    ("accuracy_canonical", "Accuracy (A first)"),
    ("accuracy_swapped", "Accuracy (B first)"),
    ("accuracy_mean", "Accuracy (avg of both orders)"),
    ("swap_consistency", "Swap consistency"),
    ("robust_accuracy", "Robust accuracy"),
    ("first_position_rate", "First-position rate"),
    ("permutation_avg_accuracy", "Permutation-averaged accuracy"),
]


def per_example_values(examples):
    """One array per metric with a value per example, so every metric is a plain mean."""
    values = {}
    values["accuracy_canonical"] = np.array([e["correct_canonical"] for e in examples], dtype=float)
    values["accuracy_swapped"] = np.array([e["correct_swapped"] for e in examples], dtype=float)
    values["accuracy_mean"] = (values["accuracy_canonical"] + values["accuracy_swapped"]) / 2.0
    values["swap_consistency"] = np.array([e["consistent"] for e in examples], dtype=float)
    values["robust_accuracy"] = np.array([e["robust"] for e in examples], dtype=float)
    # Each example gives two predictions; average the two first-slot indicators
    first_c = np.array([e["first_canonical"] for e in examples], dtype=float)
    first_s = np.array([e["first_swapped"] for e in examples], dtype=float)
    values["first_position_rate"] = (first_c + first_s) / 2.0
    values["permutation_avg_accuracy"] = np.array([e["correct_averaged"] for e in examples], dtype=float)
    return values


def bootstrap_ci(values, rng):
    n = len(values)
    means = []
    for _ in range(N_BOOTSTRAP):
        idx = rng.integers(0, n, n)
        means.append(values[idx].mean())
    low = float(np.percentile(means, 2.5))
    high = float(np.percentile(means, 97.5))
    return low, high


def paired_diff_ci(values_a, values_b, rng):
    """CI for mean(b) - mean(a), resampling the SAME examples for both judges."""
    n = len(values_a)
    diffs = []
    for _ in range(N_BOOTSTRAP):
        idx = rng.integers(0, n, n)
        diffs.append(values_b[idx].mean() - values_a[idx].mean())
    low = float(np.percentile(diffs, 2.5))
    high = float(np.percentile(diffs, 97.5))
    return low, high


def align(examples_a, examples_b):
    """Put both judges' examples in the same order so paired comparisons line up."""
    by_id = {}
    for e in examples_b:
        by_id[e["example_id"]] = e
    aligned_a = []
    aligned_b = []
    for e in examples_a:
        if e["example_id"] in by_id:
            aligned_a.append(e)
            aligned_b.append(by_id[e["example_id"]])
    return aligned_a, aligned_b


def filter_subset(examples, subset_test):
    kept = []
    for e in examples:
        if subset_test(e["subset"]):
            kept.append(e)
    return kept


def evaluate_group(group_name, standard_examples, swap_examples, rng):
    standard_examples, swap_examples = align(standard_examples, swap_examples)
    standard_values = per_example_values(standard_examples)
    swap_values = per_example_values(swap_examples)

    rows = []
    for metric_key, metric_label in METRICS:
        std_mean = float(standard_values[metric_key].mean())
        swp_mean = float(swap_values[metric_key].mean())
        std_low, std_high = bootstrap_ci(standard_values[metric_key], rng)
        swp_low, swp_high = bootstrap_ci(swap_values[metric_key], rng)
        diff_low, diff_high = paired_diff_ci(standard_values[metric_key], swap_values[metric_key], rng)
        rows.append({
            "group": group_name,
            "n": len(standard_examples),
            "metric": metric_key,
            "metric_label": metric_label,
            "standard": std_mean,
            "standard_ci_low": std_low,
            "standard_ci_high": std_high,
            "swap": swp_mean,
            "swap_ci_low": swp_low,
            "swap_ci_high": swp_high,
            "diff_swap_minus_standard": swp_mean - std_mean,
            "diff_ci_low": diff_low,
            "diff_ci_high": diff_high,
        })
    return rows


# ---------------------------------------------------------------------------
# HelpSteer2 error analysis: margin and length
# ---------------------------------------------------------------------------

def word_count(text):
    return len(text.split())


def attach_hs2_text_info(examples, hs2_val_rows):
    by_id = {}
    for r in hs2_val_rows:
        by_id[r["example_id"]] = r
    missing = 0
    for e in examples:
        if e["example_id"] not in by_id:
            missing = missing + 1
            continue
        source = by_id[e["example_id"]]
        len_a = word_count(source["response_a"])
        len_b = word_count(source["response_b"])
        e["margin"] = source["margin"]
        e["len_a"] = len_a
        e["len_b"] = len_b
        e["abs_len_diff"] = abs(len_a - len_b)
        # Relative difference: 0 = same length, 1 = one answer is empty
        e["rel_len_diff"] = abs(len_a - len_b) / max(len_a, len_b, 1)
        if len_a > len_b:
            e["longer"] = 0
        elif len_b > len_a:
            e["longer"] = 1
        else:
            e["longer"] = -1
    if missing > 0:
        print("WARNING: " + str(missing) + " HelpSteer2 predictions had no matching validation row")
    return examples


def rate(examples, key):
    if len(examples) == 0:
        return float("nan")
    total = 0
    for e in examples:
        total = total + e[key]
    return total / len(examples)


def margin_table(examples):
    rows = []
    for margin in [1, 2, 3]:
        group = []
        for e in examples:
            if e.get("margin") == margin:
                group.append(e)
        rows.append({
            "bucket": "margin " + str(margin),
            "n": len(group),
            "swap_consistency": rate(group, "consistent"),
            "robust_accuracy": rate(group, "robust"),
            "accuracy_canonical": rate(group, "correct_canonical"),
        })
    return rows


def length_buckets(examples):
    """Split HelpSteer2 into three equal-size buckets by relative length difference."""
    usable = []
    for e in examples:
        if "rel_len_diff" in e:
            usable.append(e)
    diffs = np.array([e["rel_len_diff"] for e in usable])
    cut_1 = float(np.percentile(diffs, 100.0 / 3.0))
    cut_2 = float(np.percentile(diffs, 200.0 / 3.0))
    return cut_1, cut_2


def length_table(examples, cut_1, cut_2):
    names = [
        "similar length (rel diff <= " + format(cut_1, ".2f") + ")",
        "moderate (" + format(cut_1, ".2f") + " - " + format(cut_2, ".2f") + ")",
        "very different (> " + format(cut_2, ".2f") + ")",
    ]
    groups = [[], [], []]
    for e in examples:
        if "rel_len_diff" not in e:
            continue
        if e["rel_len_diff"] <= cut_1:
            groups[0].append(e)
        elif e["rel_len_diff"] <= cut_2:
            groups[1].append(e)
        else:
            groups[2].append(e)
    rows = []
    for i in range(3):
        rows.append({
            "bucket": names[i],
            "n": len(groups[i]),
            "swap_consistency": rate(groups[i], "consistent"),
            "robust_accuracy": rate(groups[i], "robust"),
            "accuracy_canonical": rate(groups[i], "correct_canonical"),
        })
    return rows


def length_preference(examples):
    """
    How often does the judge pick the longer answer, and how often is the longer
    answer actually the gold one? Pairs with equal length are skipped.
    Uses both orders, so each example counts twice for the judge.
    """
    picks_longer = 0
    picks_total = 0
    gold_longer = 0
    gold_total = 0
    for e in examples:
        if e.get("longer", -1) == -1:
            continue
        gold_total = gold_total + 1
        if e["gold"] == e["longer"]:
            gold_longer = gold_longer + 1
        for pred in [e["pred_canonical"], e["pred_swapped"]]:
            picks_total = picks_total + 1
            if pred == e["longer"]:
                picks_longer = picks_longer + 1
    return picks_longer / max(picks_total, 1), gold_longer / max(gold_total, 1)


def inconsistent_direction(examples):
    """When a judge flips, does it flip toward the first slot or the second slot?"""
    both_first = 0
    both_second = 0
    total = 0
    for e in examples:
        if e["consistent"] == 1:
            continue
        total = total + 1
        if e["first_canonical"] == 1 and e["first_swapped"] == 1:
            both_first = both_first + 1
        if e["first_canonical"] == 0 and e["first_swapped"] == 0:
            both_second = both_second + 1
    return total, both_first, both_second


def logistic_check(examples):
    """
    Tiny logistic regression: does P(inconsistent) depend on margin and length difference
    when both are in the model together? Fit with plain gradient descent so it needs
    no extra libraries. Inputs are standardized, so coefficients are comparable.
    """
    usable = []
    for e in examples:
        if "margin" in e:
            usable.append(e)
    margin = np.array([e["margin"] for e in usable], dtype=float)
    rel_len = np.array([e["rel_len_diff"] for e in usable], dtype=float)
    y = np.array([1 - e["consistent"] for e in usable], dtype=float)

    x1 = (margin - margin.mean()) / margin.std()
    x2 = (rel_len - rel_len.mean()) / rel_len.std()
    X = np.column_stack([np.ones(len(y)), x1, x2])
    w = np.zeros(3)
    for _ in range(5000):
        p = 1.0 / (1.0 + np.exp(-X.dot(w)))
        grad = X.T.dot(p - y) / len(y)
        w = w - 0.5 * grad
    return {"intercept": float(w[0]), "margin_coef": float(w[1]), "rel_len_diff_coef": float(w[2])}


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

def write_csv(path, rows):
    if len(rows) == 0:
        return
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        for r in rows:
            writer.writerow(r)


def pct(x):
    return format(100.0 * x, ".1f") + "%"


def plot_main_metrics(rows, groups, out_path):
    show = ["accuracy_mean", "swap_consistency", "robust_accuracy", "first_position_rate", "permutation_avg_accuracy"]
    labels = ["Accuracy\n(avg orders)", "Swap\nconsistency", "Robust\naccuracy", "First-position\nrate", "Permutation-\navg accuracy"]
    fig, axes = plt.subplots(1, len(groups), figsize=(5.2 * len(groups), 4.6), sharey=True)
    if len(groups) == 1:
        axes = [axes]
    x = np.arange(len(show))
    width = 0.38
    for gi in range(len(groups)):
        ax = axes[gi]
        group_rows = {}
        for r in rows:
            if r["group"] == groups[gi]:
                group_rows[r["metric"]] = r
        for ji in range(len(JUDGES)):
            judge = JUDGES[ji]
            means = []
            err_low = []
            err_high = []
            for m in show:
                r = group_rows[m]
                means.append(r[judge])
                err_low.append(r[judge] - r[judge + "_ci_low"])
                err_high.append(r[judge + "_ci_high"] - r[judge])
            offset = (ji - 0.5) * width
            ax.bar(x + offset, means, width, yerr=[err_low, err_high], capsize=3,
                   label=JUDGE_NAMES[judge], color=["#9aa5b1", "#2f6db5"][ji])
        ax.axhline(0.5, color="black", linewidth=0.8, linestyle="--")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8)
        n = list(group_rows.values())[0]["n"]
        ax.set_title(groups[gi] + " (n=" + str(n) + ")", fontsize=10)
        ax.set_ylim(0, 1)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[0].set_ylabel("Rate")
    axes[0].legend(fontsize=8, loc="upper left")
    fig.suptitle("Standard vs swap-augmented judge (95% bootstrap CIs; dashed line = 0.5)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_bucket_analysis(margin_rows, length_rows, out_path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    panels = [("Preference margin (HelpSteer2)", margin_rows), ("Response length difference (HelpSteer2)", length_rows)]
    for pi in range(2):
        title, table = panels[pi]
        ax = axes[pi]
        buckets = []
        for r in table["standard"]:
            buckets.append(r["bucket"].split(" (")[0])
        x = np.arange(len(buckets))
        width = 0.38
        for ji in range(len(JUDGES)):
            judge = JUDGES[ji]
            values = [r["swap_consistency"] for r in table[judge]]
            ax.bar(x + (ji - 0.5) * width, values, width, label=JUDGE_NAMES[judge], color=["#9aa5b1", "#2f6db5"][ji])
        ax.set_xticks(x)
        ax.set_xticklabels(buckets, fontsize=9)
        ax.set_title(title, fontsize=10)
        ax.set_ylim(0, 1)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[0].set_ylabel("Swap consistency")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred-dir", required=True)
    parser.add_argument("--hs2-val", required=True)
    parser.add_argument("--out-dir", default="results")
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    rng = np.random.default_rng(SEED)

    data = {}
    for judge in JUDGES:
        data[judge] = {}
        for dataset in ["helpsteer2", "llmbar"]:
            data[judge][dataset] = load_judge(args.pred_dir, judge, dataset)

    # ---- Main metrics by group ----
    groups = [
        ("HelpSteer2 val", "helpsteer2", lambda s: True),
        ("LLMBar Natural", "llmbar", lambda s: s == "natural"),
        ("LLMBar Adversarial", "llmbar", lambda s: s.startswith("adversarial")),
        ("LLMBar Adv: Neighbor", "llmbar", lambda s: s == "adversarial_neighbor"),
        ("LLMBar Adv: GPTInst", "llmbar", lambda s: s == "adversarial_gptinst"),
        ("LLMBar Adv: GPTOut", "llmbar", lambda s: s == "adversarial_gptout"),
        ("LLMBar Adv: Manual", "llmbar", lambda s: s == "adversarial_manual"),
    ]
    all_rows = []
    for group_name, dataset, subset_test in groups:
        std = filter_subset(data["standard"][dataset], subset_test)
        swp = filter_subset(data["swap"][dataset], subset_test)
        all_rows.extend(evaluate_group(group_name, std, swp, rng))
    write_csv(os.path.join(args.out_dir, "metrics_summary.csv"), all_rows)
    plot_main_metrics(all_rows, ["HelpSteer2 val", "LLMBar Natural", "LLMBar Adversarial"],
                      os.path.join(args.out_dir, "main_metrics.png"))

    # ---- HelpSteer2 error analysis ----
    hs2_rows = read_jsonl(args.hs2_val)
    for judge in JUDGES:
        attach_hs2_text_info(data[judge]["helpsteer2"], hs2_rows)
    cut_1, cut_2 = length_buckets(data["standard"]["helpsteer2"])

    margin_tables = {}
    length_tables = {}
    analysis_rows = []
    extra = {}
    for judge in JUDGES:
        examples = data[judge]["helpsteer2"]
        margin_tables[judge] = margin_table(examples)
        length_tables[judge] = length_table(examples, cut_1, cut_2)
        for r in margin_tables[judge] + length_tables[judge]:
            row = {"judge": judge}
            row.update(r)
            analysis_rows.append(row)
        picks_longer, gold_longer = length_preference(examples)
        total, both_first, both_second = inconsistent_direction(examples)
        extra[judge] = {
            "picks_longer": picks_longer,
            "gold_longer": gold_longer,
            "flips": total,
            "flips_both_first": both_first,
            "flips_both_second": both_second,
            "logistic": logistic_check(examples),
        }
    write_csv(os.path.join(args.out_dir, "hs2_error_analysis.csv"), analysis_rows)
    plot_bucket_analysis(margin_tables, length_tables, os.path.join(args.out_dir, "hs2_consistency_by_margin_and_length.png"))

    # Per-example table so anyone can dig into specific flips
    per_example = []
    for judge in JUDGES:
        for dataset in ["helpsteer2", "llmbar"]:
            for e in data[judge][dataset]:
                row = {"judge": judge, "dataset": dataset}
                row.update(e)
                per_example.append(row)
    keys = []
    for r in per_example:
        for k in r.keys():
            if k not in keys:
                keys.append(k)
    for r in per_example:
        for k in keys:
            if k not in r:
                r[k] = ""
    write_csv(os.path.join(args.out_dir, "per_example.csv"), per_example)

    # ---- Readable report ----
    lines = []
    lines.append("# Metrics report: standard vs swap-augmented judge")
    lines.append("")
    lines.append("Values are point estimates with 95% bootstrap CIs (" + str(N_BOOTSTRAP) + " resamples). "
                 "Diff is swap minus standard with a paired bootstrap CI; if it excludes 0, the difference is unlikely to be noise.")
    lines.append("")
    current = None
    for r in all_rows:
        if r["group"] != current:
            current = r["group"]
            lines.append("## " + current + " (n=" + str(r["n"]) + ")")
            lines.append("")
            lines.append("| Metric | Standard | Swap-aug | Diff (swap - std) |")
            lines.append("|---|---|---|---|")
        std_text = pct(r["standard"]) + " [" + pct(r["standard_ci_low"]) + ", " + pct(r["standard_ci_high"]) + "]"
        swp_text = pct(r["swap"]) + " [" + pct(r["swap_ci_low"]) + ", " + pct(r["swap_ci_high"]) + "]"
        diff_text = format(100 * r["diff_swap_minus_standard"], "+.1f") + " pts [" + format(100 * r["diff_ci_low"], "+.1f") + ", " + format(100 * r["diff_ci_high"], "+.1f") + "]"
        lines.append("| " + r["metric_label"] + " | " + std_text + " | " + swp_text + " | " + diff_text + " |")
        if r["metric"] == METRICS[-1][0]:
            lines.append("")

    lines.append("## HelpSteer2 error analysis")
    lines.append("")
    lines.append("Length buckets split HelpSteer2 into thirds by relative word-count difference |len_A - len_B| / max(len_A, len_B).")
    lines.append("")
    lines.append("| Bucket | n | Std consistency | Swap consistency | Std robust acc | Swap robust acc |")
    lines.append("|---|---|---|---|---|---|")
    std_table = margin_tables["standard"] + length_tables["standard"]
    swp_table = margin_tables["swap"] + length_tables["swap"]
    for i in range(len(std_table)):
        a = std_table[i]
        b = swp_table[i]
        lines.append("| " + a["bucket"] + " | " + str(a["n"]) + " | " + pct(a["swap_consistency"]) + " | " + pct(b["swap_consistency"])
                     + " | " + pct(a["robust_accuracy"]) + " | " + pct(b["robust_accuracy"]) + " |")
    lines.append("")
    for judge in JUDGES:
        x = extra[judge]
        lines.append("**" + JUDGE_NAMES[judge] + "**")
        lines.append("- Picks the longer answer " + pct(x["picks_longer"]) + " of the time (gold answer is the longer one " + pct(x["gold_longer"]) + " of the time).")
        lines.append("- " + str(x["flips"]) + " inconsistent pairs: " + str(x["flips_both_first"]) + " picked the first slot both times, "
                     + str(x["flips_both_second"]) + " picked the second slot both times.")
        lg = x["logistic"]
        lines.append("- Logistic model of P(inconsistent), standardized inputs: margin coef " + format(lg["margin_coef"], "+.2f")
                     + ", relative length diff coef " + format(lg["rel_len_diff_coef"], "+.2f")
                     + " (negative = bigger value, fewer flips).")
        lines.append("")
    truncated_count = 0
    for e in data["standard"]["helpsteer2"] + data["standard"]["llmbar"]:
        truncated_count = truncated_count + e["truncated"]
    lines.append("Note: " + str(truncated_count) + " examples had a truncated input; they are kept in all metrics.")

    report_path = os.path.join(args.out_dir, "metrics_report.md")
    with open(report_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("\nWrote results to " + args.out_dir)


if __name__ == "__main__":
    main()
