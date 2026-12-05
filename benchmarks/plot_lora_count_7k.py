"""Plot throughput and mean TTFT for the rank-64, 7K LoRA-count runs."""

import csv
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


RESULTS = Path(__file__).resolve().parent / "results"
OUTPUT = RESULTS / "main_lora_count_7k_missing_r64_gpu0_r3_t60"
OLD_OREO = RESULTS / "main_oreo_lora_count_r64_gpu0_r3_t60"
SOURCES = {
    100: (RESULTS / "main_prefix_baselines_7b13b_gpu0_r3_t60/n100_r64", OLD_OREO / "n100"),
    150: (OUTPUT / "n150_r64/baselines", OLD_OREO / "n150"),
    200: (OUTPUT / "n200_r64/baselines", OUTPUT / "n200_r64/oreo"),
}
MODELS = {"7b": "Llama-7B", "13b": "Llama-13B"}
METHODS = {
    "re-prefill": ("Re-prefill", "#606971", "v", (0, (4, 2.8))),
    "attentionstore": ("AttentionStore", "#C44E13", "D", (0, (7, 2.6))),
    "hcache": ("HCache", "#087F69", "s", (0, (4, 2, 1, 2))),
    "oreo-jenga2": ("Oreo", "#1765B0", "o", "-"),
}


def load_points():
    points = {}
    for count, directories in SOURCES.items():
        trace_root = RESULTS / "main_oreo_lora_count_traces" / f"n{count}"
        trace_hashes = {
            model: hashlib.sha256((trace_root / model / "p7000_r3_t60/trace.json").read_bytes()).hexdigest()
            for model in MODELS
        }
        for directory in directories:
            with (directory / "gpu0.csv").open(newline="") as source:
                for row in csv.DictReader(source):
                    if row["prefix_tokens"] != "7000":
                        continue
                    model, method = row["model"], row["method"]
                    key = (count, model, method)
                    if key in points:
                        raise ValueError(f"Duplicate result for {key}")
                    point = json.loads(Path(row["point_file"]).read_text())
                    result = point["result"]
                    if (
                        (row["rate_req_s"], row["send_s"], row["completed_requests"]) != ("3", "60", "190")
                        or row["trace_sha256"] != trace_hashes[model]
                        or point["trace_sha256"] != trace_hashes[model]
                        or result["completed_requests"] != result["total_requests"]
                        or result["total_requests"] != 190
                        or not result["valid"]
                        or point["reset"]["status"] != "confirmed"
                    ):
                        raise ValueError(f"Incomplete or mismatched result for {key}")
                    points[key] = (float(row["output_tok_s"]), float(row["ttft_mean_ms"]) / 1000)
    expected = {(count, model, method) for count in SOURCES for model in MODELS for method in METHODS}
    if points.keys() != expected:
        raise ValueError(f"Unexpected experiment set. Missing {expected - points.keys()}, extra {points.keys() - expected}")
    return points


def main():
    points = load_points()
    counts = list(SOURCES)
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "text.color": "#162536",
        "axes.labelcolor": "#162536",
        "axes.titleweight": "bold",
        "axes.titlesize": 12,
        "axes.edgecolor": "#A6B0BD",
        "axes.linewidth": 0.75,
        "xtick.color": "#3B4857",
        "ytick.color": "#3B4857",
        "pdf.fonttype": 42,
    })
    fig, axes = plt.subplots(2, 2, figsize=(8.6, 5.55), sharex=True)
    fig.subplots_adjust(left=0.12, right=0.97, top=0.735, bottom=0.145, wspace=0.22, hspace=0.24)
    fig.text(0.5, 0.956, "Serving performance by LoRA count", ha="center", va="center", fontsize=16, weight="bold")
    fig.text(
        0.5, 0.907,
        "7,000-token prefix  ·  rank 64  ·  3 req/s for 60 s  ·  190 requests per run",
        ha="center", va="center", fontsize=10, color="#48586B",
    )
    fig.supxlabel("Configured LoRA adapters", y=0.058, fontsize=11)

    metric_labels = ("Output throughput (token/s)", "Mean TTFT (s)")
    for column, (model, title) in enumerate(MODELS.items()):
        axes[0, column].set_title(title, pad=9)
        for metric, label in enumerate(metric_labels):
            ax = axes[metric, column]
            values = []
            for method, (name, color, marker, linestyle) in METHODS.items():
                series = [points[count, model, method][metric] for count in counts]
                values.extend(series)
                is_oreo = method == "oreo-jenga2"
                ax.plot(
                    counts, series,
                    color=color, linestyle=linestyle, linewidth=2.3 if is_oreo else 1.7,
                    marker=marker, markersize=6.1 if is_oreo else 5.7,
                    markerfacecolor=color if is_oreo else "white", markeredgewidth=1.25,
                    label=name, zorder=4 if is_oreo else 3,
                )
            low, high = min(values), max(values)
            padding = 0.105 * (high - low)
            ax.set_ylim(low - padding, high + padding)
            ax.set_xlim(94, 206)
            ax.set_xticks(counts)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True, steps=[1, 2, 2.5, 5, 10]))
            ax.grid(axis="y", color="#DDE4EA", linewidth=0.7)
            ax.set_axisbelow(True)
            ax.spines[["top", "right"]].set_visible(False)
            ax.tick_params(direction="out", length=3, pad=4, width=0.7)
            if column == 0:
                ax.set_ylabel(label, labelpad=8)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.874),
        ncol=4, frameon=False, handlelength=2.9, handletextpad=0.55,
        columnspacing=1.8, borderaxespad=0,
    )

    stem = OUTPUT / "lora_count_7k_rank64"
    fig.savefig(stem.with_suffix(".png"), dpi=220, facecolor="white")
    fig.savefig(stem.with_suffix(".pdf"), facecolor="white")
    plt.close(fig)
    print(stem.with_suffix(".png"))
    print(stem.with_suffix(".pdf"))


if __name__ == "__main__":
    main()
