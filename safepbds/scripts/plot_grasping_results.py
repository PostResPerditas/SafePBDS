"""
Scatter plot of grasping trial outcomes vs object properties.

For each trial, the object's bounding-box dimension along the world Z axis
(determined by the pose) is plotted against the object weight. Success and
failure trials are colored differently, showing that flat/concave poses
(short Z dimension) are harder to grasp.

Trial outcomes and object weights are loaded from the experiment spreadsheet.
This spreadsheet is not bundled with the release; point the script at one with
the GRASPING_XLSX env var. Bounding-box dimensions come from 3D scans (see
get_object_bboxes.py).

Convention from the experiment sheet:
  - Pose axis 1 = longest bbox dimension pointing up
  - Pose axis 2 = middle bbox dimension pointing up
  - Pose axis 3 = shortest bbox dimension pointing up
  - Sign encodes orientation direction (irrelevant for height)

Object bbox dimensions are ordered: d1 >= d2 >= d3.
"""

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import openpyxl

# ---------------------------------------------------------------------------
# Object bounding-box dimensions (d1_cm, d2_cm, d3_cm), sorted d1 >= d2 >= d3,
# in centimetres.  Computed from 3D scans via get_object_bboxes.py.  Object
# weights and per-trial outcomes are loaded at runtime from the experiment
# spreadsheet (see XLSX_PATH below).
# ---------------------------------------------------------------------------
OBJECT_PROPS = {
    # object_name:    (d1,    d2,    d3)
    "ball": (9.13, 8.40, 8.21),
    "bottle": (25.11, 8.00, 7.82),
    "cameratape": (14.50, 9.53, 5.95),
    "cereal": (28.61, 19.55, 6.55),
    "cheezit": (21.08, 16.24, 6.58),
    "chicken": (9.68, 9.66, 4.60),
    "chips": (23.16, 7.78, 7.67),
    "cocoatape": (17.08, 15.29, 7.29),
    "cube": (8.05, 7.98, 6.98),
    "cylinder": (8.39, 5.94, 5.93),
    "eufy": (16.64, 9.59, 9.56),
    "flapjack": (18.79, 9.32, 5.72),
    "meat": (9.95, 8.12, 5.66),
    "mustard": (17.18, 8.91, 6.03),
    "oniontape": (12.30, 12.25, 8.01),
    "ramen": (10.37, 9.25, 9.14),
    "soup": (9.95, 6.68, 6.53),
    "triangletape": (14.93, 8.82, 8.22),
    "wafer": (22.56, 15.31, 6.44),
    "ycbmustard": (18.93, 9.61, 5.91),
}

# Display names for the legend / annotations
DISPLAY_NAMES = {
    "ball": "Ball",
    "bottle": "Bottle",
    "cameratape": "Camera (sm.)",
    "cereal": "Cereal",
    "cheezit": "Cheez-It",
    "chicken": "Chicken",
    "chips": "Chips",
    "cocoatape": "Cocoa",
    "cube": "Cube",
    "cylinder": "Cylinder",
    "eufy": "Camera (lg.)",
    "flapjack": "Flapjack",
    "meat": "Meat",
    "mustard": "Mustard",
    "oniontape": "Onion",
    "ramen": "Ramen",
    "soup": "Soup",
    "triangletape": "Prism",
    "wafer": "Wafer",
    "ycbmustard": "YCB Mustard",
}

# ---------------------------------------------------------------------------
# Experiment spreadsheet: per-trial outcomes and object weights.
# ---------------------------------------------------------------------------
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
COL_POSE = 2
COL_SUCCESS = 6
COLS_PARTIAL = (7, 8, 9, 10)
COLS_FAIL = (11, 12)
COL_SYSTEM = 14


def _resolve_sheet(wb, preferred, fallback_to_active=False):
    """Return the worksheet named ``preferred`` if present.

    The trials tab is date-stamped (e.g. ``20260323_final_experiments``) and
    gets renamed on each re-export, so fall back gracefully rather than dying
    with a bare KeyError. With ``fallback_to_active=True`` (the trials sheet) we
    use the active/only sheet; otherwise we raise a descriptive error.
    """
    if preferred in wb.sheetnames:
        return wb[preferred]
    if fallback_to_active:
        ws = wb.active
        print(
            f"[plot_grasping_results] sheet '{preferred}' not found; "
            f"falling back to active sheet '{ws.title}'. "
            f"Available: {wb.sheetnames}"
        )
        return ws
    raise KeyError(
        f"sheet '{preferred}' not found in workbook; available: {wb.sheetnames}"
    )


def load_weights(wb):
    """Return {object_key: weight_g} from the physical-properties sheet."""
    ws = _resolve_sheet(wb, WEIGHTS_SHEET)
    weights = {}
    for row in ws.iter_rows(min_row=2, values_only=True):
        name, weight_g = row[0], row[1]
        if name is None or weight_g is None or not str(weight_g).strip():
            continue
        key = name.split("(")[0].strip().lower()
        weights[key] = float(weight_g)
    return weights


def iter_trials(wb):
    """Yield (object_key, |pose|, outcome) for each grasp trial.

    outcome is "success", "partial", or "fail"; system/perception-only
    failures are excluded.
    """
    ws = _resolve_sheet(wb, TRIALS_SHEET, fallback_to_active=True)
    for r in list(ws.iter_rows(values_only=True))[2:]:
        if not r or not r[0] or r[0] not in OBJ_NAME_MAP:
            continue
        if r[COL_POSE] is None:
            continue
        key = OBJ_NAME_MAP[r[0]]
        pose = abs(int(r[COL_POSE]))
        if r[COL_SUCCESS] is not None:
            yield key, pose, "success"
        elif any(r[i] is not None for i in COLS_PARTIAL):
            yield key, pose, "partial"
        elif any(r[i] is not None for i in COLS_FAIL):
            yield key, pose, "fail"
        # else: empty row or system/perception-only failure -> excluded


def get_height_cm(obj_key, pose):
    """Return the bbox dimension along Z for the given pose (|pose| in 1..3)."""
    d1, d2, d3 = OBJECT_PROPS[obj_key]
    return {1: d1, 2: d2, 3: d3}[abs(pose)]


def main():
    parser = argparse.ArgumentParser()
    default_figs = os.path.join(os.path.dirname(__file__), "..", "..", "figures")
    parser.add_argument("--fig-dir", default=default_figs)
    args = parser.parse_args()
    os.makedirs(args.fig_dir, exist_ok=True)

    wb = openpyxl.load_workbook(XLSX_PATH, data_only=True)
    weights = load_weights(wb)

    # Collect plot data
    heights_succ, weights_succ = [], []
    heights_fail, weights_fail = [], []
    heights_part, weights_part = [], []
    labels_fail = []

    for obj, pose, outcome in iter_trials(wb):
        if obj not in OBJECT_PROPS or obj not in weights:
            continue
        h = get_height_cm(obj, pose)
        w = weights[obj]
        if outcome == "success":
            heights_succ.append(h)
            weights_succ.append(w)
        elif outcome == "partial":
            heights_part.append(h)
            weights_part.append(w)
        else:
            heights_fail.append(h)
            weights_fail.append(w)
            labels_fail.append(DISPLAY_NAMES[obj])

    if not (heights_succ or heights_fail):
        print(f"No trial data found in {XLSX_PATH}")
        return

    # Plot
    fig, ax = plt.subplots(figsize=(5, 3.5))

    ax.scatter(
        heights_succ,
        weights_succ,
        c="#2ca02c",
        marker="o",
        s=40,
        alpha=0.7,
        edgecolors="white",
        linewidths=0.5,
        label="Success",
        zorder=2,
    )
    if heights_part:
        ax.scatter(
            heights_part,
            weights_part,
            c="#ff7f0e",
            marker="s",
            s=50,
            alpha=0.8,
            edgecolors="white",
            linewidths=0.5,
            label="Partial",
            zorder=3,
        )
    ax.scatter(
        heights_fail,
        weights_fail,
        c="#d62728",
        marker="X",
        s=80,
        alpha=0.9,
        edgecolors="white",
        linewidths=0.5,
        label="Failure",
        zorder=4,
    )

    # Annotate failures
    for x, y, lbl in zip(heights_fail, weights_fail, labels_fail):
        ax.annotate(
            lbl,
            (x, y),
            textcoords="offset points",
            xytext=(6, 4),
            fontsize=7,
            color="#d62728",
        )

    ax.set_xlabel("Object height in pose (cm)", fontsize=10)
    ax.set_ylabel("Object weight (g)", fontsize=10)
    ax.legend(loc="upper left", fontsize=8, framealpha=0.9)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    outpath = os.path.join(args.fig_dir, "fig_grasping_scatter.pdf")
    fig.savefig(outpath, bbox_inches="tight")
    print(f"Saved to {outpath}")
    plt.close(fig)


if __name__ == "__main__":
    main()
