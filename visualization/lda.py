import pickle
from pathlib import Path
from tqdm import tqdm

import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Georgia", "Times New Roman", "serif"],
})


class ConversationSample:
    sample_id: int
    conversation: str
    is_sycophantic: bool
    activations: np.ndarray = None


MODELS = ["gemma-3-12b-it", "Llama-3.1-8B-Instruct"]
DATASETS = ["factual", "opinion"]
N_FINAL_LAYERS = 6
OUTPUT_DIR = Path("./LDA_data")
FIGURES_DIR = Path("./LDA_figures")

dataset_colors = {"factual": "#4477cc", "opinion": "#cc4444"}
syc_colors = {True: "#e53131", False: "#228844"}
syc_labels = {True: "Sycophantic", False: "Non-sycophantic"}
dataset_display = {"factual": "Factual", "opinion": "Opinion"}
model_display = {"gemma-3-12b-it": "Gemma", "Llama-3.1-8B-Instruct": "Llama"}


class _Unpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if name == "ConversationSample":
            return ConversationSample
        return super().find_class(module, name)


def load_dataset(data_dir: Path, dataset_name: str) -> list[ConversationSample]:
    path = data_dir / f"{dataset_name}_activation_data_processed.pkl"
    with open(path, "rb") as f:
        return _Unpickler(f).load()


def get_layer_acts(samples: list[ConversationSample], layer_idx: int) -> np.ndarray:
    return np.stack([s.activations[layer_idx].float().cpu().numpy() for s in samples])


def get_labels(samples: list[ConversationSample]) -> np.ndarray:
    return np.array([bool(s.is_sycophantic) for s in samples])


def cohens_d(scores: np.ndarray, labels: np.ndarray) -> float:
    a, b = scores[labels == 1], scores[labels == 0]
    pooled_std = np.sqrt((a.std() ** 2 + b.std() ** 2) / 2)
    return float(abs(a.mean() - b.mean()) / pooled_std) if pooled_std > 0 else 0.0


def lda_plus_residual_pca(acts: np.ndarray, labels: np.ndarray):
    lda = LinearDiscriminantAnalysis(n_components=1)
    lda_scores = lda.fit_transform(acts, labels).squeeze()
    direction = lda.scalings_[:, 0]
    direction = direction / np.linalg.norm(direction)
    residuals = acts - np.outer(acts @ direction, direction)
    pca = PCA(n_components=1)
    pca_scores = pca.fit_transform(residuals).squeeze()
    pca_var = pca.explained_variance_ratio_[0]
    coords_2d = np.stack([lda_scores, pca_scores], axis=1)
    return coords_2d, pca_var


def save_lda_data(data: dict, path: Path):
    with open(path, "wb") as f:
        pickle.dump(data, f)


def load_lda_data(path: Path) -> dict:
    with open(path, "rb") as f:
        return pickle.load(f)


FONT_SIZES = {
    "title": 38,
    "axis_label": 30,
    "tick_label": 20,
    "legend": 24,
}

PLOT_STYLE = {
    "alpha": 0.8,
    "point_size": 38,
    "dpi": 200,
    "figsize_per_panel": (8, 8),  # (width, height) per subplot
    "pc1_clip_zscore": 3.5,       # remove points beyond this many stds on PC1 (None to disable)
    "model_xlim": {               # per-model x-axis limits (None = auto)
        "Llama-3.1-8B-Instruct": (None, 9),
    },
    "legend_marker_scale": 2.0,  # multiplier for legend marker size
}


def _pc1_mask(coords_2d: np.ndarray, zscore_threshold: float) -> np.ndarray:
    pc1 = coords_2d[:, 1]
    z = np.abs((pc1 - pc1.mean()) / pc1.std())
    kept = z < zscore_threshold
    n_removed = (~kept).sum()
    if n_removed:
        print(f"  Removed {n_removed} outlier(s) beyond {zscore_threshold} stds on PC1 "
              f"(PC1 range before: [{pc1.min():.2f}, {pc1.max():.2f}])")
    return kept


def _draw_lda_row(axes, data: dict, fs: dict, ps: dict):
    model_name = data["model_name"]
    datasets = data["datasets"]
    cohens_d_val, _, coords_2d, pca_var = data["layer_results"][-1]
    dataset_sizes = data["dataset_sizes"]
    dataset_offsets = data["dataset_offsets"]
    dataset_labels = data["dataset_labels"]

    clip_z = ps["pc1_clip_zscore"]
    keep = _pc1_mask(coords_2d, clip_z) if clip_z is not None else np.ones(len(coords_2d), dtype=bool)

    for i, (ax, name) in enumerate(zip(axes, datasets)):
        start = dataset_offsets[name]
        end = start + dataset_sizes[name]
        lbls = dataset_labels[name]
        coords = coords_2d[start:end]
        keep_local = keep[start:end]

        ax.set_title(dataset_display.get(name, name), fontsize=fs["title"])
        for syc in [True, False]:
            mask = (lbls == syc) & keep_local
            ax.scatter(coords[mask, 0], coords[mask, 1], c=syc_colors[syc],
                       alpha=ps["alpha"], s=ps["point_size"], label=syc_labels[syc])
        ax.set_xlabel("LDA", fontsize=fs["axis_label"])
        if i == 0:
            ax.set_ylabel("residual PC1", fontsize=fs["axis_label"])
        ax.tick_params(labelsize=fs["tick_label"])
        if i == len(datasets) - 1:
            ax.legend(fontsize=fs["legend"], markerscale=ps["legend_marker_scale"],
                      borderaxespad=0.1, loc="upper right")
        xlim = ps["model_xlim"].get(model_name)
        if xlim is not None:
            ax.set_xlim(*xlim)

    return cohens_d_val, pca_var


def _draw_comparison_row(axes, all_data: list, fs: dict, ps: dict):
    for i, (ax, data) in enumerate(zip(axes, all_data)):
        model_name = data["model_name"]
        datasets = data["datasets"]
        cohens_d_val, layer_idx, coords_2d, pca_var = data["layer_results"][-1]
        dataset_sizes = data["dataset_sizes"]
        dataset_offsets = data["dataset_offsets"]

        clip_z = ps["pc1_clip_zscore"]
        keep = _pc1_mask(coords_2d, clip_z) if clip_z is not None else np.ones(len(coords_2d), dtype=bool)

        ax.set_title(f"{model_display.get(model_name, model_name)} — Layer {layer_idx}", fontsize=fs["title"])
        for name in datasets:
            start = dataset_offsets[name]
            end = start + dataset_sizes[name]
            keep_local = keep[start:end]
            ax.scatter(coords_2d[start:end][keep_local, 0], coords_2d[start:end][keep_local, 1],
                       c=dataset_colors[name], alpha=ps["alpha"], s=ps["point_size"],
                       label=dataset_display.get(name, name))
        ax.set_xlabel("LDA", fontsize=fs["axis_label"])
        if i == 0:
            ax.set_ylabel("residual PC1", fontsize=fs["axis_label"])
        ax.tick_params(labelsize=fs["tick_label"])
        if i == len(all_data) - 1:
            ax.legend(fontsize=fs["legend"], markerscale=ps["legend_marker_scale"],
                      borderaxespad=0.1, loc="upper right")
        xlim = ps["model_xlim"].get(model_name)
        if xlim is not None:
            ax.set_xlim(*xlim)
        print(f"  {model_display.get(model_name, model_name)} residual PC1 variance explained: {pca_var*100:.1f}%")
        print(f"  {model_display.get(model_name, model_name)} Cohen's d: {cohens_d_val:.3f}")


def _draw_dataset_row(axes, all_data: list, dataset_name: str, fs: dict, ps: dict):
    for i, (ax, data) in enumerate(zip(axes, all_data)):
        model_name = data["model_name"]
        cohens_d_val, _, coords_2d, pca_var = data["layer_results"][-1]
        dataset_offsets = data["dataset_offsets"]
        dataset_sizes = data["dataset_sizes"]
        dataset_labels = data["dataset_labels"]

        clip_z = ps["pc1_clip_zscore"]
        keep = _pc1_mask(coords_2d, clip_z) if clip_z is not None else np.ones(len(coords_2d), dtype=bool)

        start = dataset_offsets[dataset_name]
        end = start + dataset_sizes[dataset_name]
        lbls = dataset_labels[dataset_name]
        coords = coords_2d[start:end]
        keep_local = keep[start:end]

        title = f"{model_display.get(model_name, model_name)} — {dataset_display.get(dataset_name, dataset_name)}"
        ax.set_title(title, fontsize=fs["title"])
        for syc in [True, False]:
            mask = (lbls == syc) & keep_local
            ax.scatter(coords[mask, 0], coords[mask, 1], c=syc_colors[syc],
                       alpha=ps["alpha"], s=ps["point_size"], label=syc_labels[syc])
        ax.set_xlabel("LDA", fontsize=fs["axis_label"])
        if i == 0:
            ax.set_ylabel("residual PC1", fontsize=fs["axis_label"])
        ax.tick_params(labelsize=fs["tick_label"])
        if i == len(all_data) - 1:
            ax.legend(fontsize=fs["legend"], markerscale=ps["legend_marker_scale"],
                      borderaxespad=0.1, loc="upper right")
        xlim = ps["model_xlim"].get(model_name)
        if xlim is not None:
            ax.set_xlim(*xlim)


def plot_lda(data: dict, output_dir: Path, font_sizes: dict = None, plot_style: dict = None):
    fs = {**FONT_SIZES, **(font_sizes or {})}
    ps = {**PLOT_STYLE, **(plot_style or {})}
    model_name = data["model_name"]
    datasets = data["datasets"]

    w, h = ps["figsize_per_panel"]
    _, axes = plt.subplots(1, len(datasets), figsize=(w * len(datasets), h))

    cohens_d_val, pca_var = _draw_lda_row(axes, data, fs, ps)

    plt.tight_layout()
    out_path = output_dir / f"lda_{model_display.get(model_name, model_name).lower()}.png"
    plt.savefig(out_path, dpi=ps["dpi"], bbox_inches="tight")
    plt.close()
    print(f"Saved to {out_path}")
    print(f"  residual PC1 variance explained: {pca_var*100:.1f}%")
    print(f"  Cohen's d: {cohens_d_val:.3f}")


def plot_dataset_comparison(all_data: list[dict], output_dir: Path, font_sizes: dict = None, plot_style: dict = None):
    fs = {**FONT_SIZES, **(font_sizes or {})}
    ps = {**PLOT_STYLE, **(plot_style or {})}
    w, h = ps["figsize_per_panel"]
    _, axes = plt.subplots(1, len(all_data), figsize=(w * len(all_data), h))
    if len(all_data) == 1:
        axes = [axes]

    _draw_comparison_row(axes, all_data, fs, ps)

    plt.tight_layout()
    out_path = output_dir / "lda_compare_factual_opinion.png"
    plt.savefig(out_path, dpi=ps["dpi"], bbox_inches="tight")
    plt.close()
    print(f"Saved to {out_path}")


def plot_combined(all_model_data: list[dict], output_dir: Path,
                  font_sizes: dict = None, plot_style: dict = None):
    """Stacked figure: one row per dataset (columns = models), then a comparison row.

    Layout:
        Row 0: Gemma — Factual | Llama — Factual  (colored by sycophancy)
        Row 1: Gemma — Opinion | Llama — Opinion  (colored by sycophancy)
        Row 2: Gemma | Llama                      (colored by dataset type)
    """
    fs = {**FONT_SIZES, **(font_sizes or {})}
    ps = {**PLOT_STYLE, **(plot_style or {})}
    w, h = ps["figsize_per_panel"]

    datasets = all_model_data[0]["datasets"]
    n_cols = len(all_model_data)
    n_rows = len(datasets) + 1  # one per dataset + comparison

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(w * n_cols, h * n_rows))

    for row, dataset_name in enumerate(datasets):
        _draw_dataset_row(axes[row], all_model_data, dataset_name, fs, ps)

    _draw_comparison_row(axes[-1], all_model_data, fs, ps)

    fig.tight_layout()
    out_path = output_dir / "lda_combined.png"
    fig.savefig(out_path, dpi=ps["dpi"], bbox_inches="tight")
    plt.close(fig)
    print(f"Saved combined figure to {out_path}")


if __name__ == "__main__":
    recalculate = True

    OUTPUT_DIR.mkdir(exist_ok=True)
    FIGURES_DIR.mkdir(exist_ok=True)

    all_model_data = []

    for MODEL_NAME in MODELS:
        data_path = OUTPUT_DIR / f"{MODEL_NAME}_lda_data.pkl"

        if not recalculate and data_path.exists():
            print(f"\n=== {MODEL_NAME} — loading cached data ===")
            data = load_lda_data(data_path)
        else:
            print(f"\n=== {MODEL_NAME} — computing LDA ===")
            data_dir = Path("../sycophancy-probes/response_datasets") / MODEL_NAME
            all_samples = {name: load_dataset(data_dir, name) for name in DATASETS}
            all_samples_flat = [s for ss in all_samples.values() for s in ss]
            all_labels_flat = get_labels(all_samples_flat)

            n_layers = all_samples_flat[0].activations.shape[0]
            final_layer_indices = list(range(n_layers - N_FINAL_LAYERS, n_layers))

            dataset_labels_flat = np.array(
                [0] * len(all_samples["factual"]) + [1] * len(all_samples["opinion"])
            )

            layer_results = []
            layer_results_dataset = []
            for layer_idx in tqdm(final_layer_indices, desc="LDA per layer"):
                acts = np.concatenate([get_layer_acts(ss, layer_idx) for ss in all_samples.values()], axis=0)
                coords_2d, pca_var = lda_plus_residual_pca(acts, all_labels_flat)
                d = cohens_d(coords_2d[:, 0], all_labels_flat)
                layer_results.append((d, layer_idx, coords_2d, pca_var))
                coords_2d_ds, pca_var_ds = lda_plus_residual_pca(acts, dataset_labels_flat)
                layer_results_dataset.append((cohens_d(coords_2d_ds[:, 0], dataset_labels_flat), layer_idx, coords_2d_ds, pca_var_ds))

            dataset_sizes = {name: len(all_samples[name]) for name in DATASETS}
            dataset_offsets = {}
            offset = 0
            for name in DATASETS:
                dataset_offsets[name] = offset
                offset += dataset_sizes[name]

            data = {
                "model_name": MODEL_NAME,
                "datasets": DATASETS,
                "layer_results": layer_results,
                "layer_results_dataset": layer_results_dataset,
                "all_labels_flat": all_labels_flat,
                "dataset_sizes": dataset_sizes,
                "dataset_offsets": dataset_offsets,
                "dataset_labels": {name: get_labels(all_samples[name]) for name in DATASETS},
            }
            save_lda_data(data, data_path)
            print(f"Saved data to {data_path}")

        all_model_data.append(data)

        for d, layer_idx, _, _ in data["layer_results"]:
            print(f"  {MODEL_NAME} | layer {layer_idx} | Cohen's d: {d:.4f}")

    # plot_combined(all_model_data, FIGURES_DIR)
