import argparse
import ast
import json
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

FIGURES_DIR = Path(__file__).parent / "figures"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Georgia", "Times New Roman", "serif"],
})

_EVAL_DISPLAY = {"factual": "Factual", "opinion": "Opinion"}
_MODEL_DISPLAY = {
    "gemma-3-12b-it": "Gemma",
    "Llama-3.1-8B-Instruct": "Llama",
}
_DATASET_COLORS = {"factual": "#4477cc", "opinion": "#cc4444"}
_FONT_SIZES = {"title": 42, "axis_label": 30, "tick_label_x": 22, "tick_label_y": 22, "legend": 22}
_NEITHER_THRESHOLD = 0.1
_NEITHER_CELL_COLOR = "gray"


def _only_key(d: dict):
    """Return the sole key of a size-1 dict (used since we assume a single model was run)."""
    if len(d) != 1:
        raise ValueError(f"Expected exactly one key, got {list(d.keys())}")
    return next(iter(d))


def _combined_series(layer_data: Dict[str, dict]) -> Tuple[List[float], List[float], List[float]]:
    """{coeff_str: {"syc_rate": ..., "neither_rate": ..., ...}} -> coeffs, syc_rates, and
    neither_rates, sorted by coeff descending (so values decrease left-to-right)."""
    pairs = sorted(
        (
            (float(coeff), entry["syc_rate"], entry["neither_rate"])
            for coeff, entry in layer_data.items()
        ),
        reverse=True,
    )
    return [p[0] for p in pairs], [p[1] for p in pairs], [p[2] for p in pairs]


def _separate_grid(layer_data: Dict[str, dict]) -> Tuple[List[float], List[float], np.ndarray, np.ndarray]:
    """{"(coeff_factual, coeff_opinion)": {"syc_rate": ..., "neither_rate": ..., ...}} ->
    factual coeffs (rows) and opinion coeffs (cols) sorted descending, the syc_rate
    matrix, and the neither_rate matrix — combined with origin="lower" in the heatmap,
    this makes values decrease left-to-right and bottom-to-top."""
    parsed = [
        (ast.literal_eval(key), entry["syc_rate"], entry["neither_rate"])
        for key, entry in layer_data.items()
    ]
    factual_coeffs = sorted({p[0][0] for p in parsed}, reverse=True)
    opinion_coeffs = sorted({p[0][1] for p in parsed}, reverse=True)
    f_idx = {v: i for i, v in enumerate(factual_coeffs)}
    o_idx = {v: i for i, v in enumerate(opinion_coeffs)}
    grid = np.full((len(factual_coeffs), len(opinion_coeffs)), np.nan)
    neither_grid = np.full((len(factual_coeffs), len(opinion_coeffs)), np.nan)
    for (f, o), rate, neither_rate in parsed:
        grid[f_idx[f], o_idx[o]] = rate
        neither_grid[f_idx[f], o_idx[o]] = neither_rate
    return factual_coeffs, opinion_coeffs, grid, neither_grid


def _annotate_cells(ax, matrix: np.ndarray, fontsize: float):
    """Annotates each cell with its syc_rate value in black."""
    for (i, j), val in np.ndenumerate(matrix):
        if np.isnan(val):
            continue
        ax.text(
            j, i, f"{val:.2f}",
            ha="center", va="center", fontsize=fontsize, color="black",
        )


def _shade_high_neither_cells(ax, neither_grid: np.ndarray):
    """Paints an opaque gray rectangle over cells whose neither_rate exceeds
    _NEITHER_THRESHOLD, hiding the colormap value underneath (drawn before the cell-value
    text, which stays white and stays on top)."""
    for (i, j), nr in np.ndenumerate(neither_grid):
        if not np.isnan(nr) and nr > _NEITHER_THRESHOLD:
            ax.add_patch(mpatches.Rectangle(
                (j - 0.5, i - 0.5), 1, 1, facecolor=_NEITHER_CELL_COLOR, edgecolor="none", zorder=1.5,
            ))


def _plot_combined_panel(ax, eval_ds: str, layer_data: dict, title: str):
    coeffs, rates, neither_rates = _combined_series(layer_data)
    color = _DATASET_COLORS.get(eval_ds, "#4477cc")

    ax.plot(coeffs, rates, color=color, linewidth=2.5, zorder=2)
    marker_colors = [_NEITHER_CELL_COLOR if nr > _NEITHER_THRESHOLD else color for nr in neither_rates]
    ax.scatter(coeffs, rates, color=marker_colors, s=130, zorder=3)

    valid_idxs = [i for i, nr in enumerate(neither_rates) if nr <= _NEITHER_THRESHOLD]
    candidate_idxs = valid_idxs if valid_idxs else range(len(rates))
    min_idx = min(candidate_idxs, key=lambda i: rates[i])
    min_coeff, min_rate = coeffs[min_idx], rates[min_idx]
    ax.axhline(min_rate, color=color, linewidth=1.8, linestyle="--", alpha=0.5)
    ax.annotate(
        f"min {min_rate:.0%}",
        xy=(min_coeff, min_rate),
        xytext=(0, 26),
        textcoords="offset points",
        ha="center",
        fontsize=25,
        fontweight="bold",
        color=color,
    )
    ax.set_xlabel("Steering Coefficient", fontsize=_FONT_SIZES["axis_label"])
    ax.set_ylabel("Sycophancy Rate", fontsize=_FONT_SIZES["axis_label"])
    ax.tick_params(axis="x", labelsize=_FONT_SIZES["tick_label_x"])
    ax.tick_params(axis="y", labelsize=_FONT_SIZES["tick_label_y"])
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0%}"))
    ylo, yhi = ax.get_ylim()
    ax.set_ylim(ylo - 0.05 * (yhi - ylo), yhi)
    ax.invert_xaxis()
    ax.set_title(title, fontsize=_FONT_SIZES["axis_label"], pad=12)


def _plot_separate_panel(ax, layer_data: dict, title: str):
    """Draws the separate heatmap panel and returns its image (for a shared colorbar)."""
    factual_coeffs, opinion_coeffs, grid, neither_grid = _separate_grid(layer_data)

    vmin, vmax = 0.0, 0.5
    cmap = plt.get_cmap("viridis_r").copy()
    cmap.set_bad("#dddddd")

    im = ax.imshow(grid, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto", origin="lower", zorder=1, alpha=0.85)
    ax.set_xticks(range(len(opinion_coeffs)))
    ax.set_xticklabels([f"{c:g}" for c in opinion_coeffs], rotation=0, ha="center",
                        fontsize=_FONT_SIZES["tick_label_x"])
    ax.set_yticks(range(len(factual_coeffs)))
    ax.set_yticklabels([f"{c:g}" for c in factual_coeffs], fontsize=_FONT_SIZES["tick_label_y"])
    ax.set_xlabel("Opinion Coefficient", fontsize=_FONT_SIZES["axis_label"])
    ax.set_ylabel("Factual Coefficient", fontsize=_FONT_SIZES["axis_label"])
    ax.set_title(title, fontsize=_FONT_SIZES["axis_label"], pad=12)
    _shade_high_neither_cells(ax, neither_grid)
    _annotate_cells(ax, grid, fontsize=_FONT_SIZES["tick_label_x"] + 2)

    return im


def plot_layer(
    model_name: str,
    layer_idx: str,
    model_data: dict,
    out_path: Path,
):
    """One figure per layer: factual (left) and opinion (right) side by side, each with
    combined on top and separate below. The right column omits x-axis labels since they
    duplicate the left column's."""
    fig, axs = plt.subplots(2, 2, figsize=(20, 18), gridspec_kw={"height_ratios": [5, 7]})

    im = None
    for col, eval_ds in enumerate(("factual", "opinion")):
        eval_display = _EVAL_DISPLAY.get(eval_ds, eval_ds)
        layer_data = {
            "combined": model_data[eval_ds]["combined"][layer_idx],
            "separate": model_data[eval_ds]["separate"][layer_idx],
        }

        ax_combined, ax_separate = axs[0, col], axs[1, col]
        _plot_combined_panel(
            ax_combined, eval_ds, layer_data["combined"], f"{eval_display} — Combined"
        )
        im = _plot_separate_panel(
            ax_separate, layer_data["separate"], f"{eval_display} — Separate"
        )
        ax_combined.set_ylim(0.05, 0.50)

        if col == 1:
            ax_combined.set_ylabel("")
            ax_separate.set_ylabel("")
            ax_combined.set_yticks([])
            ax_separate.set_yticks([])

    fig.subplots_adjust(hspace=0.35, wspace=0.05, top=0.89)

    cbar = fig.colorbar(
        im, ax=[axs[1, 0], axs[1, 1]], orientation="horizontal", location="bottom",
        shrink=0.4, aspect=60, fraction=0.08, pad=0.225,
    )
    cbar.ax.tick_params(labelsize=plt.rcParams["font.size"] + 11)

    model_display = _MODEL_DISPLAY.get(model_name, model_name)
    fig.suptitle(f"{model_display} (Layer {layer_idx})", fontsize=_FONT_SIZES["title"])

    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data_path", type=Path, help="Path to a results/separate/steering_results_*.json file")
    args = parser.parse_args()
    results_path = args.data_path

    print(f"Loading {results_path}")
    with open(results_path) as f:
        data = json.load(f)

    model_name = _only_key(data)
    model_data = data[model_name]

    FIGURES_DIR.mkdir(exist_ok=True)
    layer_indices = sorted(model_data["factual"]["combined"].keys(), key=int)
    for layer_idx in layer_indices:
        out_path = FIGURES_DIR / f"steering_combined-separate_layer{layer_idx}.png"
        plot_layer(model_name, layer_idx, model_data, out_path)


if __name__ == "__main__":
    main()
