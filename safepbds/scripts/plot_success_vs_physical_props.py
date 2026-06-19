"""
Correlate grasp success rate with object physical properties.

The experiment spreadsheet is not bundled with the release; point the script at
one with the GRASPING_XLSX env var. Data sources:
  - Trial outcomes: '20260323_final_experiments' sheet of the spreadsheet
  - Object weights:  'Object physical properties' sheet of the same file
  - Bounding-box dimensions (d1 >= d2 >= d3, cm): OBJECT_PROPS in
    safepbds/scripts/plot_grasping_results.py (computed from 3D scans via
    safepbds/scripts/get_object_bboxes.py)

Per-object success score: (n_success + 0.5 * n_partial) / n_trials.

Produces a two-panel scatter (success vs weight; success vs shortest
bbox dimension) annotated with Spearman rank correlations, plus a
per-object summary table printed to stdout.
"""

import argparse
import os
import sys
from collections import Counter, defaultdict

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import openpyxl
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_grasping_results import OBJECT_PROPS, DISPLAY_NAMES


def setup_ieee_style():
    """IEEE-style serif fonts (Times-compatible) + stix math."""
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": [
                "Nimbus Roman",
                "Times New Roman",
                "Times",
                "Liberation Serif",
                "DejaVu Serif",
            ],
            "mathtext.fontset": "stix",
            "axes.labelsize": 9,
            "axes.titlesize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "figure.titlesize": 10,
            "pdf.fonttype": 42,  # TrueType (embeddable)
            "ps.fonttype": 42,
        }
    )


DEFAULT_XLSX = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "..",
    "data",
    "grasping_experiments.xlsx",
)
XLSX_PATH = os.environ.get("GRASPING_XLSX", DEFAULT_XLSX)
TRIALS_SHEET = "20260323_final_experiments"
WEIGHTS_SHEET = "Object physical properties"

# Excel object-name -> OBJECT_PROPS key
OBJ_NAME_MAP = {
    "ball": "ball",
    "bottle": "bottle",
    "Cameratape (smallcamera)": "cameratape",
    "Cereal": "cereal",
    "cheezit (cracker)": "cheezit",
    "Chicken": "chicken",
    "chips": "chips",
    "Cocoatape (cocoa)": "cocoatape",
    "cube": "cube",
    "Cylinder": "cylinder",
    "eufy (largecamera)": "eufy",
    "Flapjack": "flapjack",
    "Meat": "meat",
    "Mustard": "mustard",
    "Oniontape  (onion)": "oniontape",
    "Ramen": "ramen",
    "Soup": "soup",
    "Triangletape (prism)": "triangletape",
    "Wafer": "wafer",
    "Ycbmustard": "ycbmustard",
}

# Column layout of the experiment sheet (0-indexed).
#   0 object, 2 pose, 6 success mark, 7-10 partial (thumb/index/middle/ring),
#   11-12 failure, 14 system/perception failure (excluded from N).
COL_SUCCESS = 6
COLS_PARTIAL = (7, 8, 9, 10)
COLS_FAIL = (11, 12)
COL_SYSTEM = 14


def load_weights(wb):
    ws = wb[WEIGHTS_SHEET]
    weights = {}
    for row in ws.iter_rows(min_row=2, values_only=True):
        name, weight_g = row[0], row[1]
        if name is None or weight_g is None or not str(weight_g).strip():
            continue
        key = name.strip().lower()
        weights[key] = float(weight_g)
    return weights


def load_outcomes(wb):
    """Return per-(object_key, |pose|) outcome counters.

    Per the xlsx header, column 'Pose' encodes which bbox axis is
    pointing up (|pose| in {1,2,3}; sign encodes +/-y orientation and is
    irrelevant for vertical length).
    """
    ws = wb[TRIALS_SHEET]
    counts = defaultdict(Counter)
    rows = list(ws.iter_rows(values_only=True))
    for r in rows[2:]:
        if not r or not r[0]:
            continue
        obj_raw = r[0]
        if obj_raw not in OBJ_NAME_MAP:
            print(f"WARNING: unknown object '{obj_raw}' -- skipping")
            continue
        if r[2] is None:
            continue
        key = OBJ_NAME_MAP[obj_raw]
        pose = abs(int(r[2]))
        success = r[COL_SUCCESS] is not None
        partial = any(r[i] is not None for i in COLS_PARTIAL)
        fail = any(r[i] is not None for i in COLS_FAIL)
        sys_fail = len(r) > COL_SYSTEM and r[COL_SYSTEM] is not None
        if sys_fail and not (success or partial or fail):
            continue  # exclude system/perception-only failures
        if success:
            counts[(key, pose)]["success"] += 1
        elif partial:
            counts[(key, pose)]["partial"] += 1
        elif fail:
            counts[(key, pose)]["fail"] += 1
    return counts


def aggregate_by_object(counts_by_pose):
    agg = defaultdict(Counter)
    for (key, _pose), c in counts_by_pose.items():
        for outcome, n in c.items():
            agg[key][outcome] += n
    return agg


def success_score(c):
    """Weighted score per trial: success = 1.0, partial = 0.5, fail = 0.

    Per (object, pose) the denominator is the number of trials at that
    pose (typically 2 or 3), so scores take values like 2.5/3 or 1.5/2.
    """
    n = c["success"] + c["partial"] + c["fail"]
    if n == 0:
        return None, 0
    return (c["success"] + 0.5 * c["partial"]) / n, n


def print_table(keys, weights, dims_d3, scores, raw):
    print("=" * 92)
    print(
        f"{'Object':<16} {'Weight g':>9} {'d3 cm':>7} {'d2 cm':>7} {'d1 cm':>7} "
        f"{'S':>3} {'P':>3} {'F':>3} {'N':>3} {'Rate':>6}"
    )
    print("-" * 92)
    for k in keys:
        c = raw[k]
        n = c["success"] + c["partial"] + c["fail"]
        d1, d2, d3 = OBJECT_PROPS[k]
        rate_str = f"{scores[k] * 100:5.1f}%" if scores[k] is not None else "  n/a"
        wt_str = f"{weights[k]:>9.0f}" if k in weights else f"{'n/a':>9}"
        print(
            f"{k:<16} {wt_str} {d3:>7.2f} {d2:>7.2f} {d1:>7.2f} "
            f"{c['success']:>3} {c['partial']:>3} {c['fail']:>3} {n:>3} "
            f"{rate_str:>6}"
        )


def plot(args, keys, weights, dims_d3, scores):
    w = np.array([weights[k] for k in keys])
    d = np.array([dims_d3[k] for k in keys])
    s = np.array([scores[k] for k in keys])
    names = [DISPLAY_NAMES[k] for k in keys]

    # Composite "difficulty" proxy: heavier + shorter = harder.
    # Use rank-based combination so units don't dominate: sum of
    # rank(weight, ascending) + rank(-d3, ascending).
    from scipy.stats import rankdata

    diff = rankdata(w) + rankdata(-d)

    rho_w, p_w = spearmanr(w, s)
    rho_d, p_d = spearmanr(d, s)
    rho_c, p_c = spearmanr(diff, s)

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5), sharey=True)

    panels = [
        (axes[0], w, "Object weight (g)", rho_w, p_w),
        (axes[1], d, "Shortest bbox dimension d3 (cm)", rho_d, p_d),
        (
            axes[2],
            diff,
            "Composite rank (heavier + shorter  \u2192  harder)",
            rho_c,
            p_c,
        ),
    ]
    for ax, xvals, xlabel, rho, p in panels:
        colors = plt.cm.RdYlGn(s)
        ax.scatter(
            xvals, s * 100, c=colors, s=80, edgecolor="black", linewidth=0.5, zorder=3
        )
        for x, y, n in zip(xvals, s * 100, names):
            ax.annotate(
                n,
                (x, y),
                textcoords="offset points",
                xytext=(4, 4),
                fontsize=6.5,
                alpha=0.9,
            )
        if len(xvals) >= 2:
            slope, intercept = np.polyfit(xvals, s * 100, 1)
            xs = np.linspace(xvals.min(), xvals.max(), 50)
            ax.plot(xs, slope * xs + intercept, "--", color="gray", alpha=0.6, zorder=2)
        ax.set_xlabel(xlabel, fontsize=10)
        ax.set_ylim(-5, 108)
        ax.grid(axis="y", alpha=0.3)
        ax.axhline(100, color="black", linewidth=0.5, alpha=0.3)
        ax.set_title(
            f"Spearman $\\rho$ = {rho:+.2f}  (p = {p:.3f})",
            fontsize=10,
        )

    axes[0].set_ylabel(
        "Success score (%)\n(success=1, partial=0.5, fail=0)", fontsize=10
    )
    fig.suptitle(
        f"Grasp success vs object physical properties "
        f"({TRIALS_SHEET}, n={len(keys)} objects, 6 trials each)",
        fontsize=11,
    )
    fig.tight_layout()
    path = os.path.join(args.fig_dir, "fig_success_vs_physical_props.pdf")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved {path}")

    return rho_w, rho_d, rho_c


def plot_joint_weight_vs_vertical(args, keys, weights, counts_by_pose):
    """Joint scatter: X = weight, Y = vertical bbox dim for that trial pose.

    Sized at IEEE \\columnwidth (3.5 in) with axis/legend text at 8 pt to
    match the LaTeX \\caption text (\\footnotesize for the 10 pt class).
    Marker shape encodes |pose|, colour encodes success score.
    """
    pose_marker = {1: "o", 2: "s", 3: "^"}
    pose_label = {1: "longest up", 2: "middle up", 3: "shortest up"}

    fig, ax = plt.subplots(figsize=(3.5, 2.1))
    # Custom colormap: red->orange->yellow->green ramp.  The 100% endpoint
    # is a mid-saturation green so success-marker fills stay distinguishable
    # from the black marker edges (very dark greens read as near-black).
    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list(
        "score",
        ["#b71c1c", "#e65100", "#f9a825", "#7cb342", "#388e3c"],
    )

    # Marker area proportional to trial count: s = 6 * n (so 2:3:6 exactly).
    size_for_n = {2: 12, 3: 18, 6: 36}
    for (k, pose), c in sorted(counts_by_pose.items()):
        if k not in weights:
            continue
        n = c["success"] + c["partial"] + c["fail"]
        if n == 0:
            continue
        score = (c["success"] + 0.5 * c["partial"]) / n
        d_vert = OBJECT_PROPS[k][pose - 1]
        x = weights[k]
        ax.scatter(
            x,
            d_vert,
            marker=pose_marker[pose],
            s=size_for_n.get(n, 20),
            c=[cmap(score)],
            edgecolors="black",
            linewidth=0.4,
            zorder=3,
        )

    sc = ax.scatter([], [], c=[], cmap=cmap, vmin=0, vmax=100)
    cbar = fig.colorbar(sc, ax=ax, pad=0.02, fraction=0.05, aspect=22)
    cbar.set_label("Success (%)", fontsize=8)
    cbar.ax.tick_params(labelsize=7)

    # Legend proxies match the data style: filled neutral gray, thin black
    # edge. Pose legend uses the n=3 marker size; trial-count legend uses
    # the actual per-n sizes so sphere area scales with trial count.
    legend_fc = "0.75"
    pose_handles = [
        plt.Line2D(
            [0],
            [0],
            marker=pose_marker[p],
            color="w",
            markerfacecolor=legend_fc,
            markeredgecolor="black",
            markeredgewidth=0.4,
            markersize=size_for_n[3] ** 0.5,
            label=pose_label[p],
        )
        for p in (1, 2, 3)
    ]
    trial_handles = [
        plt.Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            markerfacecolor=legend_fc,
            markeredgecolor="black",
            markersize=size_for_n[n] ** 0.5,
            markeredgewidth=0.4,
            label=f"{n} trials",
        )
        for n in (2, 3, 6)
    ]
    # Combine pose and trial-count legends into a single 2-row x 3-col
    # legend placed above the plot.  The plot region itself is dense and
    # any in-axes placement covers at least one data marker, so the
    # legend lives above the axes via bbox_to_anchor.
    combined_handles = pose_handles + trial_handles
    ax.legend(
        handles=combined_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=3,
        framealpha=0.9,
        fontsize=7,
        handlelength=0.8,
        handletextpad=0.3,
        borderpad=0.2,
        columnspacing=0.8,
        labelspacing=0.2,
    )

    ax.set_xlabel("Weight (g)", fontsize=8)
    ax.set_ylabel("Vertical axis length (cm)", fontsize=8)
    ax.tick_params(labelsize=7, pad=2)
    ax.grid(alpha=0.3, linewidth=0.4)
    for spine in ax.spines.values():
        spine.set_linewidth(0.6)
    ax.margins(x=0.04, y=0.08)

    fig.tight_layout(pad=0.05)
    path2 = os.path.join(args.fig_dir, "fig_success_joint_weight_d3.pdf")
    fig.savefig(path2, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"Saved {path2}")


def main():
    parser = argparse.ArgumentParser()
    default_figs = os.path.join(os.path.dirname(__file__), "..", "..", "figures")
    parser.add_argument("--fig-dir", default=default_figs)
    args = parser.parse_args()
    os.makedirs(args.fig_dir, exist_ok=True)

    setup_ieee_style()

    wb = openpyxl.load_workbook(XLSX_PATH, data_only=True)
    weights_by_lowname = load_weights(wb)  # lowercased Excel name -> grams
    counts_by_pose = load_outcomes(wb)  # (key, |pose|) -> Counter
    outcomes_by_obj = aggregate_by_object(counts_by_pose)

    # Excel name stems (lowercased, pre-parenthesis) map onto OBJECT_PROPS keys.
    stem_to_weight = {
        name.split("(")[0].strip(): w for name, w in weights_by_lowname.items()
    }

    keys = sorted(k for k in OBJECT_PROPS if k in outcomes_by_obj)

    weights = {}
    dims_d3 = {}
    scores = {}
    missing_weight = []
    for k in keys:
        w = stem_to_weight.get(k)
        if w is None:
            missing_weight.append(k)
            continue
        weights[k] = w
        dims_d3[k] = OBJECT_PROPS[k][2]  # d3 = shortest
        score, _ = success_score(outcomes_by_obj[k])
        scores[k] = score

    if missing_weight:
        print(f"WARNING: no weight found for {missing_weight}; excluding")
        keys = [k for k in keys if k not in missing_weight]

    print_table(keys, weights, dims_d3, scores, outcomes_by_obj)
    plot(args, keys, weights, dims_d3, scores)
    plot_joint_weight_vs_vertical(args, keys, weights, counts_by_pose)


if __name__ == "__main__":
    main()
