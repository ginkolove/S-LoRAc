# /// script
# requires-python = ">=3.9"
# dependencies = ["matplotlib>=3.6"]
# ///
"""Export the Llama-13B and Llama-30B full-reconstruction sweeps."""

import json
from pathlib import Path
from typing import NamedTuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator


DRAW_DIR = Path(__file__).resolve().parent
RESULTS = DRAW_DIR.parent / "benchmarks/results"
REPORTS_13B = {
    tokens: RESULTS / "main_oreo_gpu0_r3_t60" / "13b" / f"p{tokens}" / "oreo-jenga2" / "rate3_seed42.json"
    for tokens in (3000, 5000, 7000, 10000, 12000)
}
REPORTS_30B = {
    tokens: RESULTS / run / f"p{tokens}" / "rate1_seed42.json"
    for run, lengths in (
        ("llama30b_jenga2_gpu0_1rps_10s_af532o3o", (1000, 2000, 3000)),
        ("llama30b_jenga2_gpu0_1rps_10s_h___i0od", (1500, 2500)),
    )
    for tokens in lengths
}
OUTPUT = DRAW_DIR / "full_prefix_concurrency.png"

INK = "#20252D"
BLUE = "#445E92"
LIGHT_BLUE = "#9EC5E8"
ORANGE = "#DB8823"


class Point(NamedTuple):
    tokens: int
    loras: float
    running: float
    output_tokens_per_second: float


def load_sweep(paths):
    points = []
    conditions = set()
    for tokens, path in sorted(paths.items()):
        report = json.loads(path.read_text(encoding="utf-8"))
        result, runtime = report["result"], report["runtime"]
        if (report["mode"] != "minikv-full_reconstruct" or report["full_reconstruct_layout"] != "v1cache-jenga2"
                or not result["valid"] or report["reset"]["status"] != "confirmed"):
            raise ValueError(f"Expected a valid v1cache-jenga2 full-reconstruction run in {path}")
        if result["completed_requests"] != result["total_requests"]:
            raise ValueError(f"Incomplete replay in {path}")
        conditions.add((runtime["total_budget_tokens"], report["request_rate"], result["total_requests"],
                        result["steady_start"], result["steady_end"]))
        points.append(Point(tokens, runtime["running_unique_loras"]["p50"], runtime["running_batch_size"]["p50"],
                            result["output_tokens_per_s_total"]))
    if len(conditions) != 1:
        raise ValueError("The KV budget, request rate, request count and sampling window must match within a sweep.")
    return points


def draw_concurrency(ax, points, count_ticks, throughput_ticks, *, count_label="", throughput_label=""):
    x = range(len(points))
    throughput_ax = ax.twinx()
    lora_bars = ax.bar([position - 0.18 for position in x], [p.loras for p in points],
                       width=0.33, color=BLUE, edgecolor=INK, linewidth=0.9, zorder=2)
    request_bars = ax.bar([position + 0.18 for position in x], [p.running for p in points],
                          width=0.33, color=LIGHT_BLUE, edgecolor=INK, linewidth=0.9, zorder=2)
    throughput, = throughput_ax.plot(x, [p.output_tokens_per_second for p in points],
                                     color=ORANGE, linewidth=2.4, linestyle="--", marker="s", markersize=6,
                                     markerfacecolor="white", markeredgecolor=ORANGE, markeredgewidth=1.4)

    ax.set_xlim(-0.5, len(points) - 0.5)
    ax.set_xticks(x, [f"{p.tokens / 1000:g}K" for p in points])
    ax.set_xlabel("Shared prefix length (tokens)", fontsize=24, labelpad=5)
    ax.set_ylabel(count_label, fontsize=24, labelpad=5)
    throughput_ax.set_ylabel(throughput_label, fontsize=24, rotation=270, va="bottom", labelpad=5)
    for axis, y_ticks in ((ax, count_ticks), (throughput_ax, throughput_ticks)):
        axis.set_ylim(y_ticks[0], y_ticks[-1])
        axis.set_yticks(y_ticks)
        axis.yaxis.set_minor_locator(MultipleLocator(y_ticks.step / 2))
        axis.tick_params(which="major", length=4, width=0.9, labelsize=22, colors=INK)
        axis.tick_params(axis="y", which="minor", length=2.5, width=0.7, colors=INK)
    ax.set_axisbelow(True)
    ax.grid(axis="y", which="major", color="#BCC3CB", linewidth=0.7)
    ax.grid(axis="y", which="minor", color="#C4CAD1", linewidth=0.65, linestyle=(0, (3, 3)))
    ax.spines["right"].set_visible(False)
    throughput_ax.spines[["left", "top", "bottom"]].set_visible(False)
    for spine in (ax.spines["left"], ax.spines["top"], ax.spines["bottom"], throughput_ax.spines["right"]):
        spine.set_color(INK)
        spine.set_linewidth(1)
    return lora_bars, request_bars, throughput


def main():
    llama_13b = load_sweep(REPORTS_13B)
    llama_30b = load_sweep(REPORTS_30B)
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "text.color": INK,
        "axes.labelcolor": INK,
        "pdf.fonttype": 42,
    })
    fig, (left, right) = plt.subplots(ncols=2, figsize=(12.3, 7))
    fig.subplots_adjust(left=0.085, right=0.915, bottom=0.22, top=0.867, wspace=0.26)
    handles = draw_concurrency(left, llama_13b, range(0, 26, 5), range(0, 301, 60),
                               count_label="Count (median)")
    draw_concurrency(right, llama_30b, range(0, 7), range(0, 61, 10),
                     throughput_label="Throughput (tok/s)")
    fig.legend(handles, ["Active LoRA adapters", "Concurrent requests", "Output throughput"],
               loc="upper center", bbox_to_anchor=(0.025, 0.985, 0.95, 0), ncol=3,
               mode="expand", frameon=False, fontsize=23, handlelength=1.2,
               handletextpad=0.45, borderpad=0.25, borderaxespad=0)
    for ax, label in ((left, "(a) Llama-13B"), (right, "(b) Llama-30B")):
        ax.text(0.5, -0.23, label, transform=ax.transAxes, ha="center", va="top", fontsize=26)
    for path in (OUTPUT, OUTPUT.with_suffix(".pdf")):
        fig.savefig(path, dpi=230, bbox_inches="tight", pad_inches=0.05, facecolor="white")
        print(path)
    plt.close(fig)


if __name__ == "__main__":
    main()
