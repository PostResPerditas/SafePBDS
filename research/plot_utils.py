from pathlib import Path

import matplotlib as mpl


RESEARCH_DIR = Path(__file__).resolve().parent
FIGURE_DIR = RESEARCH_DIR / "figures"
RESULT_DIR = RESEARCH_DIR / "results"

MM_TO_INCH = 1.0 / 25.4
SINGLE_COLUMN = 86.0 * MM_TO_INCH
DOUBLE_COLUMN = 178.0 * MM_TO_INCH


def set_plot_style():

    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 7,

        "axes.labelsize": 7,
        "axes.titlesize": 7,
        "xtick.labelsize": 6,
        "ytick.labelsize": 6,
        "legend.fontsize": 6,

        "axes.linewidth": 0.6,
        "lines.linewidth": 1.0,
        "lines.markersize": 3.0,

        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,

        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",

        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.dpi": 300,

        "figure.figsize": (
            SINGLE_COLUMN,
            0.75 * SINGLE_COLUMN
        )
    })


def save_figure(fig, experiment, name):

    output_dir = FIGURE_DIR / experiment
    output_dir.mkdir(parents=True, exist_ok=True)

    for suffix in ("pdf", "png"):

        fig.savefig(
            output_dir / f"{name}.{suffix}",
            dpi=300
        )
