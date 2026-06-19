"""Generate a single exploration-tree figure for the in-hand reorientation paper.

Renders one direction (CW or CCW) per invocation. LaTeX subfigure layout is
handled on the paper side.

Usage:
    python safepbds/scripts/plot_inhand_tree_figure.py \
        --pkl sim_results/final_reorientation/cylinder_60x85/clockwise/...pkl \
        --out figures/fig_inhand_tree_cw.pdf
"""

import argparse
import os
import sys

import dill
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import collections as mc
from matplotlib.lines import Line2D
import numpy as np

plt.rcParams.update(
    {
        "text.usetex": True,
        "text.latex.preamble": r"\usepackage{amsmath,amssymb}",
        "font.family": "serif",
        "font.size": 24,
        "axes.titlesize": 28,
        "axes.labelsize": 26,
        "xtick.labelsize": 22,
        "ytick.labelsize": 22,
        "legend.fontsize": 20,
    }
)

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from safepbds.planning.object_surface_gaiting_grid_planner import (
    compute_cumulative_rotation_signed,
)

FINGER_COLORS = {
    "INDEX": "red",
    "MIDDLE": "green",
    "RING": "blue",
    "THUMB": "purple",
    None: "black",
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pkl", required=True, help="Path to grid-search snapshot pkl")
    parser.add_argument("--out", required=True, help="Output PDF path")
    parser.add_argument(
        "--direction",
        choices=["clockwise", "counterclockwise"],
        default=None,
        help="Override target direction (default: read from planner_config)",
    )
    args = parser.parse_args()

    with open(args.pkl, "rb") as f:
        data = dill.load(f)

    all_nodes = data["all_nodes"]
    planner_config = data["planner_config"]
    direction = args.direction or planner_config.get("target_rotation_direction")
    if direction not in {"clockwise", "counterclockwise"}:
        raise ValueError(f"Unknown direction: {direction}")

    root = next(n for n in all_nodes if n.parent is None)
    # Plot signed Z-yaw directly: negative for CW, positive for CCW.
    target_sign = -1.0 if direction == "clockwise" else 1.0

    rot_cache = {}

    def rot(n):
        k = id(n)
        if k not in rot_cache:
            rot_cache[k] = compute_cumulative_rotation_signed(n, root.state)
        return rot_cache[k]

    # Best node: whichever reached farthest in the target direction.
    best_node = max(all_nodes, key=lambda n: target_sign * rot(n))

    tree_lines = []
    tree_pts = np.empty((len(all_nodes), 2))
    tree_colors = []
    for i, n in enumerate(all_nodes):
        tree_pts[i] = (n.depth, rot(n))
        fm = n.finger_moved.name if n.finger_moved else None
        tree_colors.append(FINGER_COLORS[fm])
        if n.parent is not None:
            tree_lines.append(((n.parent.depth, rot(n.parent)), (n.depth, rot(n))))

    best_lines = []
    best_pts = []
    best_colors = []
    cur = best_node
    while cur is not None:
        best_pts.append((cur.depth, rot(cur)))
        fm = cur.finger_moved.name if cur.finger_moved else None
        best_colors.append(FINGER_COLORS[fm])
        if cur.parent is not None:
            best_lines.append(
                ((cur.parent.depth, rot(cur.parent)), (cur.depth, rot(cur)))
            )
        cur = cur.parent
    best_pts = np.array(best_pts)

    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.add_collection(
        mc.LineCollection(
            tree_lines, colors="gray", alpha=0.18, linewidths=0.5, zorder=1
        )
    )
    ax.scatter(
        tree_pts[:, 0],
        tree_pts[:, 1],
        c=tree_colors,
        s=3,
        alpha=0.18,
        linewidths=0,
        zorder=2,
    )
    best_edge_colors = best_colors[: len(best_lines)]
    ax.add_collection(
        mc.LineCollection(
            best_lines, colors=best_edge_colors, alpha=1.0, linewidths=1.6, zorder=4
        )
    )
    ax.scatter(
        best_pts[:, 0],
        best_pts[:, 1],
        c=best_colors,
        s=30,
        edgecolors="black",
        linewidths=0.5,
        alpha=1.0,
        zorder=5,
    )

    ax.set_xlabel("Tree depth")
    ax.set_ylabel(r"Object yaw (deg)")
    ax.grid(True, alpha=0.3)
    ax.margins(x=0.02, y=0.05)

    # Show the legend only on the CW panel; the CCW panel sits next to it
    # in the paper figure and shares the same color encoding, so a second
    # copy is redundant clutter.
    if target_sign < 0:
        legend_handles = [
            Line2D(
                [0],
                [0],
                marker="o",
                linestyle="None",
                markerfacecolor="red",
                markeredgecolor="none",
                label="Index",
            ),
            Line2D(
                [0],
                [0],
                marker="o",
                linestyle="None",
                markerfacecolor="green",
                markeredgecolor="none",
                label="Middle",
            ),
            Line2D(
                [0],
                [0],
                marker="o",
                linestyle="None",
                markerfacecolor="blue",
                markeredgecolor="none",
                label="Ring",
            ),
            Line2D(
                [0],
                [0],
                marker="o",
                linestyle="None",
                markerfacecolor="purple",
                markeredgecolor="none",
                label="Thumb",
            ),
        ]
        ax.legend(handles=legend_handles, loc="upper right", frameon=True, fontsize=20)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    plt.tight_layout()
    plt.savefig(args.out, dpi=200, bbox_inches="tight")
    png_out = os.path.splitext(args.out)[0] + ".png"
    plt.savefig(png_out, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Saved {args.out}")
    print(f"Saved {png_out}")


if __name__ == "__main__":
    main()
