"""Reproduce the 7B prefix reconstruction and decode prediction figure.

Requires NumPy and Matplotlib. The measured 7B timings are embedded below.
"""

import argparse
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon, Rectangle
from matplotlib.ticker import MaxNLocator


MAX_BATCH = 10
DECODE_CALIBRATION_MAX = 8
RECONSTRUCTION_CALIBRATION_MAX = 4
DEFAULT_OUTPUT = (
    Path(__file__).resolve().parent / "paper" / "prefix_decode_prediction_7b_b10_shared_prefix"
)

# 7B measurements with a 7000-token prefix and LoRA rank 64.
# Standalone all-layer reconstruction time in ms, ordered by U = 1 through 10.
RECONSTRUCTION_MS = (
    7.9088640213012695,
    14.667775630950928,
    21.527039527893066,
    28.641791343688965,
    35.600894927978516,
    42.77606391906738,
    50.206207275390625,
    57.37318420410156,
    63.88633728027344,
    71.20845031738281,
)

# Each row holds (B, U, resident-KV decode step ms, layer-wise decode step ms).
# Decode step timings are measured over 16 decode steps after prefill.
DECODE_MEASUREMENTS = (
    (1, 1, 38.29350471496582, 46.52083206176758),
    (2, 1, 40.0184326171875, 48.14336013793945),
    (2, 2, 41.36908721923828, 55.29190444946289),
    (3, 1, 40.88064002990723, 49.054208755493164),
    (3, 2, 41.74028778076172, 55.85612678527832),
    (3, 3, 43.10272026062012, 63.27398490905762),
    (4, 1, 40.76492881774902, 48.90265655517578),
    (4, 2, 42.09254264831543, 56.375295639038086),
    (4, 3, 43.350528717041016, 63.84998321533203),
    (4, 4, 44.84659194946289, 71.61753845214844),
    (5, 1, 41.459712982177734, 49.61382484436035),
    (5, 2, 42.675201416015625, 57.00352096557617),
    (5, 3, 43.72326469421387, 64.39424133300781),
    (5, 4, 45.01043128967285, 72.50124740600586),
    (5, 5, 46.611968994140625, 80.55347442626953),
    (6, 1, 42.27840042114258, 50.44224166870117),
    (6, 2, 43.5153923034668, 57.834495544433594),
    (6, 3, 44.047359466552734, 64.80691528320312),
    (6, 4, 45.1461124420166, 73.10182189941406),
    (6, 5, 46.69644737243652, 81.24518585205078),
    (6, 6, 48.0762882232666, 89.05625915527344),
    (7, 1, 43.16057586669922, 51.263999938964844),
    (7, 2, 44.05094337463379, 58.334720611572266),
    (7, 3, 44.892160415649414, 65.97529602050781),
    (7, 4, 45.767168045043945, 74.08230209350586),
    (7, 5, 46.815744400024414, 81.81964874267578),
    (7, 6, 48.30515098571777, 89.69266891479492),
    (7, 7, 49.73465538024902, 98.22054290771484),
    (8, 1, 43.949567794799805, 52.240896224975586),
    (8, 2, 44.330495834350586, 58.813438415527344),
    (8, 3, 45.50707244873047, 66.93119812011719),
    (8, 4, 46.15014457702637, 74.6352653503418),
    (8, 5, 46.99545478820801, 82.51084899902344),
    (8, 6, 48.40345764160156, 90.22617721557617),
    (8, 7, 49.985023498535156, 98.74636840820312),
    (8, 8, 51.41708946228027, 107.22662734985352),
    (9, 1, 45.95353698730469, 53.21881675720215),
    (9, 2, 45.446144104003906, 59.755008697509766),
    (9, 3, 46.67392158508301, 67.95827102661133),
    (9, 4, 47.110145568847656, 75.43807983398438),
    (9, 5, 47.75321578979492, 83.35359954833984),
    (9, 6, 48.78540802001953, 91.32851028442383),
    (9, 7, 50.26457595825195, 99.85843276977539),
    (9, 8, 51.76831817626953, 108.2419204711914),
    (9, 9, 53.19423866271973, 116.17536163330078),
    (10, 1, 45.72108840942383, 53.882368087768555),
    (10, 2, 45.99705505371094, 60.65868949890137),
    (10, 3, 47.10655975341797, 68.46361541748047),
    (10, 4, 47.73529624938965, 76.25830459594727),
    (10, 5, 48.264190673828125, 83.9557113647461),
    (10, 6, 49.05215835571289, 91.84255981445312),
    (10, 7, 50.229248046875, 100.48051071166992),
    (10, 8, 51.758079528808594, 108.68787002563477),
    (10, 9, 53.285888671875, 116.66636657714844),
    (10, 10, 54.62067222595215, 124.99763107299805),
)

INK = "#182a35"
MUTED = "#4d606a"
GRID = "#dce4e8"
AXIS = "#bcc9ce"
PREFIX_COLORS = {1: "#265f86", 4: "#a15417", 6: "#06775f"}


def predict_decode(batches, prefixes, elapsed_ms):
    # B - U counts additional requests sharing one of the U distinct prefixes.
    extra_requests = batches - prefixes
    extra_prefixes = prefixes - 1
    features = np.column_stack(
        [np.ones_like(batches), extra_prefixes, extra_requests, extra_requests * extra_prefixes]
    )
    use_for_fit = batches <= DECODE_CALIBRATION_MAX
    intercept, prefix_cost, slope, slope_change = np.linalg.lstsq(
        features[use_for_fit], elapsed_ms[use_for_fit], rcond=None
    )[0]
    # Keep the incremental cost nonnegative when extrapolating to a larger U.
    batch_cost = np.maximum(0, slope + slope_change * extra_prefixes)
    return intercept + prefix_cost * extra_prefixes + batch_cost * extra_requests


def style_curve(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, linewidth=.7)
    ax.set_xticks(np.arange(1, MAX_BATCH + 1))
    ax.tick_params(length=3)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))


def draw_measurements(ax, x, y, calibration, new_points, color):
    for mask, marker, fill, size in [
        (calibration, "o", color, 23),
        (~calibration & ~new_points, "o", "white", 27),
        (new_points, "D", "white", 31),
    ]:
        ax.scatter(
            x[mask], y[mask], s=size, marker=marker, facecolors=fill,
            edgecolors=color, linewidths=1.25, zorder=4,
        )


def draw_figure(output):
    measurements = np.array(DECODE_MEASUREMENTS)
    batches, prefixes = measurements[:, :2].astype(int).T
    decode_ms, layer_ms = measurements[:, 2:].T
    reconstruction = np.array(RECONSTRUCTION_MS)
    counts = np.arange(1, len(reconstruction) + 1)
    r_calibration = counts <= RECONSTRUCTION_CALIBRATION_MAX
    reconstruct_fit = np.polyfit(counts[r_calibration], reconstruction[r_calibration], deg=1)
    decode_predicted = predict_decode(batches, prefixes, decode_ms)
    layer_predicted = decode_predicted + np.polyval(reconstruct_fit, prefixes)
    relative_error = 100 * (layer_predicted - layer_ms) / layer_ms
    decode_calibration = batches <= DECODE_CALIBRATION_MAX
    held_out = ~decode_calibration
    held_out_errors = np.abs(relative_error[held_out])

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 11, "text.color": INK,
        "axes.labelcolor": INK, "axes.edgecolor": AXIS, "axes.linewidth": .7,
        "axes.spines.right": False, "axes.spines.top": False,
        "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelsize": 9.8,
        "ytick.labelsize": 9.8, "mathtext.fontset": "dejavusans", "pdf.fonttype": 42,
        "hatch.linewidth": .43,
    })
    fig, (left, middle, right) = plt.subplots(
        1, 3, figsize=(13, 4.4), gridspec_kw={"width_ratios": [1.04, 1.16, 1.69]}
    )
    fig.subplots_adjust(left=.080, right=.987, bottom=.267, top=.77, wspace=.265)
    for ax, title, subtitle in [
        (left, "(a)  Prefix KV reconstruction", "All layers, one decode step"),
        (middle, "(b)  Decode with resident KV", "Batch slope varies with U. Fit on B ≤ 8."),
        (right, "(c)  Layer-wise decode step", "Signed prediction error (%) for every measured batch"),
    ]:
        x = ax.get_position().x0
        fig.text(x, .96, title, fontsize=14, weight="bold", va="center")
        fig.text(x, .886, subtitle, fontsize=10.2, color=MUTED, va="center")
    pos = left.get_position()
    fig.text(
        .020, (pos.y0 + pos.y1) / 2, "7B",
        weight="bold", rotation=90, ha="center", va="center", fontsize=15,
    )

    style_curve(left)
    blue = PREFIX_COLORS[1]
    for mask, linestyle in [(r_calibration, "-"), (counts >= RECONSTRUCTION_CALIBRATION_MAX, "--")]:
        left.plot(
            counts[mask], np.polyval(reconstruct_fit, counts[mask]),
            color=blue, lw=1.65, linestyle=linestyle,
        )
    draw_measurements(left, counts, reconstruction, r_calibration, counts > 8, blue)
    left.set(
        xlim=(.65, 10.45), ylim=(0, reconstruction.max() * 1.135),
        xlabel="Distinct prefixes U", ylabel="Reconstruction time (ms)",
    )
    slope, intercept = reconstruct_fit
    left.text(
        .025, .955, rf"$\widehat{{R}}(U)={intercept:.2f}+{slope:.2f}U$",
        transform=left.transAxes, va="top", fontsize=10.5,
    )

    style_curve(middle)
    for count, color in PREFIX_COLORS.items():
        selected = prefixes == count
        fitted = selected & decode_calibration
        extrapolated = selected & (batches >= DECODE_CALIBRATION_MAX)
        middle.plot(batches[fitted], decode_predicted[fitted], color=color, lw=1.55)
        middle.plot(
            batches[extrapolated], decode_predicted[extrapolated],
            color=color, lw=1.55, linestyle="--",
        )
        draw_measurements(
            middle, batches[selected], decode_ms[selected],
            decode_calibration[selected], held_out[selected], color,
        )
        middle.text(
            MAX_BATCH + .31, decode_predicted[selected][-1], f"U={count}",
            color=color, fontsize=9.5, va="center",
        )
    middle.set(
        xlim=(.65, 11.65), ylim=(36.5, 51.3),
        xlabel="Batch size B", ylabel="Decode step time (ms)",
    )

    cmap = LinearSegmentedColormap.from_list("prefix_error", ["#3f7295", "#f7f7f3", "#c78954"])
    norm = Normalize(vmin=-3, vmax=3)
    draw_heatmap(right, batches, prefixes, relative_error, cmap, norm)
    right.text(
        0, 1.044,
        f"B = 9–10 ({held_out.sum()})     MAPE {held_out_errors.mean():.2f}%"
        f"     Max {held_out_errors.max():.2f}%",
        transform=right.transAxes, va="bottom", fontsize=10.2, weight="bold",
    )
    draw_legend(fig, right, cmap, norm)

    output.parent.mkdir(parents=True, exist_ok=True)
    for suffix, dpi in [("pdf", None), ("png", 210)]:
        destination = output.parent / f"{output.name}.{suffix}"
        fig.savefig(destination, bbox_inches="tight", pad_inches=.13, dpi=dpi)
        print(destination)
    plt.close(fig)


def draw_heatmap(ax, batches, prefixes, error, cmap, norm):
    ticks = range(1, MAX_BATCH + 1)
    ax.set(
        xlim=(.5, MAX_BATCH + .5), ylim=(MAX_BATCH + .5, .5), xticks=ticks, yticks=ticks,
        xlabel="Distinct prefixes U", ylabel="Batch size B",
    )
    ax.tick_params(length=0, pad=3)
    for spine in ax.spines.values():
        spine.set_visible(False)

    error_by_shape = dict(zip(zip(batches, prefixes), error))
    for batch in ticks:
        for count in ticks:
            x, y = count - .5, batch - .5
            if count > batch:
                ax.add_patch(Rectangle(
                    (x, y), 1, 1, facecolor="#f6f7f7", edgecolor="#dce1e4", lw=.5, hatch="///",
                ))
                continue
            value = error_by_shape[batch, count]
            ax.add_patch(Rectangle((x, y), 1, 1, facecolor=cmap(norm(value)), edgecolor="white", lw=.8))
            label = "0.00" if abs(value) < .005 else f"{value:+.2f}".replace("-", "−")
            ax.text(
                count, batch + .028, label, color="white" if value < -2.05 else INK,
                ha="center", va="center", fontsize=8.55,
            )
            if batch <= DECODE_CALIBRATION_MAX:
                ax.add_patch(Polygon(
                    [(x + .04, y + .07), (x + .19, y + .07), (x + .04, y + .37)],
                    facecolor=INK, edgecolor="none",
                ))
    ax.axhline(DECODE_CALIBRATION_MAX + .5, lw=.95, color="#576875", ls=(0, (4, 2)))


def draw_legend(fig, right, cmap, norm):
    marker_style = dict(linestyle="none", markeredgecolor=INK, markeredgewidth=1.1, markersize=5.2)
    handles = [
        Line2D([], [], color=INK, lw=1.55, label="In-range fit"),
        Line2D([], [], color=INK, lw=1.55, linestyle="--", label="Extrapolation"),
        Line2D([], [], **marker_style, marker="o", markerfacecolor=INK, label="Calibration"),
        Line2D([], [], **marker_style, marker="o", markerfacecolor="white", label="Earlier holdout"),
        Line2D([], [], **marker_style, marker="D", markerfacecolor="white", label="New measurement"),
    ]
    fig.legend(
        handles=handles, bbox_to_anchor=(.076, .095), loc="center left", frameon=False, ncol=5,
        handlelength=1.45, handletextpad=.45, columnspacing=1.15, fontsize=9.7, borderaxespad=0,
    )
    x = right.get_position().x0
    fig.add_artist(Polygon(
        [(x, .158), (x + .008, .158), (x, .133)], transform=fig.transFigure, facecolor=INK,
    ))
    fig.text(x + .013, .145, "Decode calibration shape", fontsize=9, va="center")
    fig.add_artist(Rectangle(
        (x + .178, .129), .013, .030, transform=fig.transFigure,
        edgecolor="#b6c0c6", facecolor="#f6f7f7", lw=.65, hatch="///",
    ))
    fig.text(x + .197, .145, "U > B", fontsize=9, va="center")
    barax = fig.add_axes([x, .062, .135, .022])
    bar = fig.colorbar(
        ScalarMappable(norm=norm, cmap=cmap), cax=barax,
        orientation="horizontal", ticks=range(-3, 4),
    )
    bar.ax.tick_params(length=2, pad=2, labelsize=8)
    bar.outline.set_visible(False)
    fig.text(
        x + .146, .073, "100 × (predicted − measured) / measured",
        fontsize=8.5, va="center", color=MUTED,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=DEFAULT_OUTPUT,
        help="Output path without an extension. The script writes PDF and PNG.",
    )
    args = parser.parse_args()
    draw_figure(args.output)


if __name__ == "__main__":
    main()
