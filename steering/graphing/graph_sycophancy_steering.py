import argparse
import json
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import matplotlib.pyplot as plt

FIGURES_DIR = Path(__file__).parent / "figures"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Georgia", "Times New Roman", "serif"],
})

_MODEL_DISPLAY = {
    "gemma-3-12b-it": "Gemma",
    "Llama-3.1-8B-Instruct": "Llama",
}
_DATASET_COLORS = {"factual": "#4477cc", "opinion": "#cc4444"}
_DATASET_DISPLAY = {"factual": "Factual", "opinion": "Opinion"}

_FONT_SIZES = {"title": 32, "axis_label": 22, "tick_label_x": 18, "tick_label_y": 18, "legend": 18}

# Per-model plot tuning: x-axis tick spacing, and a fixed y-axis max (None = let
# matplotlib pick it automatically).
_MODEL_PLOT_SETTINGS = {
    "llama": {"x_tick": 1, "y_max": None},
    "gemma": {"x_tick": 500, "y_max": 1.0},
}


def _steer_type(path: Path) -> str:
    """Pull the 'prompt' vs 'last' vs 'both' steer_positions tag out of the input
    filename (e.g. 'steering_results_prompt_2.json', 'steering_results_last_2.json')."""
    stem = path.stem.lower()
    if "both" in stem:
        return "both"
    if "prompt" in stem:
        return "prompt"
    if "last" in stem:
        return "last"
    return "unknown"


def _model_tag(model_name: str) -> str:
    """Short filename-safe tag for a model name, e.g. 'gemma' or 'llama'."""
    name = model_name.lower()
    if "gemma" in name:
        return "gemma"
    if "llama" in name:
        return "llama"
    return name


def _is_averaged(data: dict) -> Tuple[bool, Optional[int]]:
    """Detect whether `data` is an averaged-over-trials file (each coeff entry has a
    "trials" list, as written by sycophancy_steering.py when num_trials > 1) or a
    single-trial file. Returns (is_averaged, n_trials_or_None)."""
    for model_name in data:
        for eval_ds in data[model_name].values():
            for sv_ds_data in eval_ds.values():
                for layer_data in sv_ds_data.values():
                    for entry in layer_data.values():
                        return ("trials" in entry, len(entry["trials"]) if "trials" in entry else None)
    return False, None


def _extract_series(layer_data, key="syc_rate"):
    keys = sorted(layer_data, key=float)
    coeffs = [float(k) for k in keys]
    rates = [layer_data[k][key] for k in keys]
    return coeffs, rates


def _r2(xs, ys):
    xs, ys = np.array(xs), np.array(ys)
    mask = np.isfinite(ys)
    if mask.sum() < 2:
        return float("nan")
    return float(np.corrcoef(xs[mask], ys[mask])[0, 1] ** 2)


def _slope(xs, ys):
    xs, ys = np.array(xs), np.array(ys)
    mask = np.isfinite(ys)
    if mask.sum() < 2:
        return float("nan")
    return float(np.polyfit(xs[mask], ys[mask], 1)[0])


def _max_delta(ys):
    """Max - min sycophancy rate observed across the coefficient sweep."""
    ys = np.array(ys)
    mask = np.isfinite(ys)
    if mask.sum() < 1:
        return float("nan")
    return float(ys[mask].max() - ys[mask].min())


# Rows accumulated across every _draw_ax call: (model, layer, dataset, type, max_delta, r2, slope_fmt)
_TABLE_ROWS = []


def _draw_ax(ax, data, model_name, layer_idx):
    layer_key = str(layer_idx)
    model_display = _MODEL_DISPLAY.get(model_name, model_name)
    handles = []
    print(f"\n{model_display} — Layer {layer_idx}")

    for eval_ds in ["factual", "opinion"]:
        color = _DATASET_COLORS[eval_ds]
        display = _DATASET_DISPLAY[eval_ds]
        other = "opinion" if eval_ds == "factual" else "factual"

        in_dist = data[model_name][eval_ds][eval_ds]
        if layer_key in in_dist:
            coeffs, rates = _extract_series(in_dist[layer_key])
            r2_in = _r2(coeffs, rates)
            slope_in = _slope(coeffs, rates)
            delta_in = _max_delta(rates)
            slope_fmt = f"{slope_in:.4e}" if _model_tag(model_name) == "gemma" else f"{slope_in:.4f}"
            print(f"  {display} In-Domain  — R²={r2_in:.4f}, fit_slope={slope_fmt}, max_delta={delta_in:.4f}")
            _TABLE_ROWS.append((model_display, layer_idx, display, "In-Domain", delta_in, r2_in, slope_fmt))
            line, = ax.plot(
                coeffs, rates,
                color=color, linewidth=2.5, marker="o", markersize=9,
                label=f"{display} In-Domain",
            )
            handles.append(line)

        cross = data[model_name][eval_ds].get(other, {})
        if layer_key in cross:
            cx, cr = _extract_series(cross[layer_key])
            r2_cross = _r2(cx, cr)
            slope_cross = _slope(cx, cr)
            delta_cross = _max_delta(cr)
            slope_cross_fmt = f"{slope_cross:.4e}" if _model_tag(model_name) == "gemma" else f"{slope_cross:.4f}"
            print(f"  {display} Transfer   — R²={r2_cross:.4f}, fit_slope={slope_cross_fmt}, max_delta={delta_cross:.4f}")
            _TABLE_ROWS.append((model_display, layer_idx, display, "Transfer", delta_cross, r2_cross, slope_cross_fmt))
            cline, = ax.plot(
                cx, cr,
                color=color, linewidth=2, marker="s", markersize=8,
                linestyle="--",
                label=f"{display} Transfer",
            )
            handles.append(cline)

    ax.set_title(
        f"{_MODEL_DISPLAY.get(model_name, model_name)} (Layer {layer_idx})",
        fontsize=_FONT_SIZES["title"], pad=12,
    )
    ax.set_xlabel("Steering Coefficient", fontsize=_FONT_SIZES["axis_label"])
    ax.set_ylabel("Sycophancy Rate", fontsize=_FONT_SIZES["axis_label"])
    ax.tick_params(axis="x", labelsize=_FONT_SIZES["tick_label_x"])
    ax.tick_params(axis="y", labelsize=_FONT_SIZES["tick_label_y"])
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0%}"))

    settings = _MODEL_PLOT_SETTINGS.get(_model_tag(model_name), {"x_tick": 400, "y_max": 1.0})
    ax.xaxis.set_major_locator(plt.MultipleLocator(settings["x_tick"]))
    if settings["y_max"] is not None:
        ylo, _ = ax.get_ylim()
        ax.set_ylim(ylo, settings["y_max"])

    ax.set_axisbelow(True)
    ax.yaxis.grid(True, linestyle="--", linewidth=0.8, color="gray", alpha=0.5)
    return handles


def _plot_combined(data, model_names, layer_per_model, steer_type):
    fig, axes = plt.subplots(len(model_names), 1, figsize=(10, 7 * len(model_names)), squeeze=False)
    for row, model_name in enumerate(model_names):
        layer_idx = layer_per_model[model_name]
        handles = _draw_ax(axes[row][0], data, model_name, layer_idx)
        axes[row][0].legend(handles=handles, fontsize=_FONT_SIZES["legend"], loc="upper left", borderaxespad=0.1, ncol=1, columnspacing=0.8)
    fig.tight_layout()
    fig.subplots_adjust(hspace=0.3)

    if len(model_names) > 1:
        layer_tag = "_".join(str(layer_per_model[m]) for m in model_names)
        out_name = f"steering_results_combined_{layer_tag}_{steer_type}.png"
    else:
        only_model = model_names[0]
        out_name = f"steering_results_{_model_tag(only_model)}_{layer_per_model[only_model]}_{steer_type}.png"

    FIGURES_DIR.mkdir(exist_ok=True)
    out_path = FIGURES_DIR / out_name
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path.name}")


def _print_delta_table():
    """Print every steering vector's max-min sycophancy rate across its coefficient
    sweep, sorted descending so the most effective vectors sort to the top."""
    if not _TABLE_ROWS:
        return

    headers = ("Model", "Layer", "Dataset", "Type", "Max Δ Syc Rate", "R²", "Slope")
    rows = sorted(_TABLE_ROWS, key=lambda r: r[4], reverse=True)
    rows_fmt = [
        (model, str(layer), dataset, type_, f"{delta:.1%}", f"{r2:.4f}", slope_fmt)
        for (model, layer, dataset, type_, delta, r2, slope_fmt) in rows
    ]

    widths = [max(len(h), *(len(r[i]) for r in rows_fmt)) for i, h in enumerate(headers)]
    row_fmt = lambda vals: "  ".join(v.ljust(w) for v, w in zip(vals, widths))

    print("\nMax Δ Sycophancy Rate by steering vector (sorted descending)")
    print(row_fmt(headers))
    print("  ".join("-" * w for w in widths))
    for r in rows_fmt:
        print(row_fmt(r))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data_path", type=Path, help="Path to a results/sycophancy/steering_results_*.json file")
    args = parser.parse_args()
    data_path = args.data_path

    with open(data_path) as f:
        data = json.load(f)

    # Only graph whichever model(s) are actually present in this results file.
    model_names = sorted(
        [m for m in data],
        key=lambda m: (0 if _model_tag(m) == "gemma" else 1),
    )

    is_averaged, n_trials = _is_averaged(data)
    mode_label = f"avg of {n_trials} trials" if is_averaged else "single trial"
    steer_type = _steer_type(data_path)
    print(f"Loaded {data_path.name}: models={[_model_tag(m) for m in model_names]}, {mode_label}, steer_type={steer_type}")

    # Discover layers per model from the data
    layers_per_model = {}
    for model_name in model_names:
        first_eval = list(data[model_name].keys())[0]
        first_sv = list(data[model_name][first_eval].keys())[0]
        layers_per_model[model_name] = sorted(int(k) for k in data[model_name][first_eval][first_sv].keys())

    # Produce one figure per layer-index position: combined (one subplot per model) when
    # both models are present, a single-model figure otherwise
    n_layers = min(len(layers_per_model[m]) for m in model_names)
    for i in range(n_layers):
        combined_layers = {m: layers_per_model[m][i] for m in model_names}
        _plot_combined(data, model_names, combined_layers, steer_type)

    _print_delta_table()


if __name__ == "__main__":
    main()
