import pickle
from pathlib import Path
from tqdm import tqdm

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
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
N_FINAL_LAYERS = 1
OUTPUT_DIR = Path("./LDA_data")
FIGURES_DIR = Path(__file__).parent

dataset_colors = {"factual": "#6b88bb", "opinion": "#cd4444"}
class_colors = {"sycophantic": "#5B5B5B", "non_sycophantic": "#5B5B5B"}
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
    lda_var = float(np.var(lda_scores) / np.sum(np.var(acts, axis=0)))
    residuals = acts - np.outer(acts @ direction, direction)
    pca = PCA(n_components=1)
    pca_scores = pca.fit_transform(residuals).squeeze()
    pca_var = pca.explained_variance_ratio_[0]
    coords_2d = np.stack([lda_scores, pca_scores], axis=1)
    return coords_2d, lda_var, pca_var


def save_lda_data(data: dict, path: Path):
    with open(path, "wb") as f:
        pickle.dump(data, f)


def load_lda_data(path: Path) -> dict:
    with open(path, "rb") as f:
        return pickle.load(f)


FONT_SIZES = {
    "title": 35,
    "axis_label": 30,
    "tick_label": 20,
    "legend": 35,
}

PLOT_STYLE = {
    "point_alpha": 0.6,
    "cross_alpha": 0.6,
    "point_size": 35,
    "cross_size": 70,
    "cross_linewidth": 2,
    "dpi": 300,
    "figsize_per_panel": (8, 8),  # (width, height) per subplot
    "pc1_clip_zscore": 3.5,       # remove points beyond this many stds on PC1 (None to disable)
    "model_xlim": {               # per-model x-axis limits (None = auto)
        "Llama-3.1-8B-Instruct": (None, 9),
    },
    "legend_marker_scale": 2.0,   # scales scatter point sizes in legend
    "legend_marker_size": 12,     # size of the circle/cross Line2D handles
    "legend_column_spacing": 1.75, # horizontal space between legend items
    "legend_handletextpad": 0.6,  # space between marker and its label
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



def _draw_comparison_row(axes, all_data: list, fs: dict, ps: dict):
    for i, (ax, data) in enumerate(zip(axes, all_data)):
        model_name = data["model_name"]
        datasets = data["datasets"]
        cohens_d_val, layer_idx, coords_2d, lda_var, pca_var = data["layer_results"][-1]
        dataset_sizes = data["dataset_sizes"]
        dataset_offsets = data["dataset_offsets"]

        clip_z = ps["pc1_clip_zscore"]
        keep = _pc1_mask(coords_2d, clip_z) if clip_z is not None else np.ones(len(coords_2d), dtype=bool)

        ax.set_title(f"{model_display.get(model_name, model_name)} — Layer {layer_idx}", fontsize=fs["title"])
        dataset_labels = data["dataset_labels"]
        for name in datasets:
            start = dataset_offsets[name]
            end = start + dataset_sizes[name]
            keep_local = keep[start:end]
            lbls = dataset_labels[name]
            coords_slice = coords_2d[start:end]
            for syc in [True, False]:
                mask = (lbls == syc) & keep_local
                rgb = mcolors.to_rgb(dataset_colors[name])
                if syc:
                    color = (*rgb, ps["point_alpha"])
                    ax.scatter(coords_slice[mask, 0], coords_slice[mask, 1],
                               c=[color],
                               edgecolors='none',
                               s=ps["point_size"],
                               marker='o',
                               label=dataset_display.get(name, name))
                else:
                    cross_color = (*rgb, ps["cross_alpha"])
                    ax.scatter(coords_slice[mask, 0], coords_slice[mask, 1],
                               c=[cross_color],
                               s=ps["cross_size"],
                               linewidths=ps["cross_linewidth"],
                               marker='x',
                               label='_nolegend_')
        ax.set_xlabel("LDA", fontsize=fs["axis_label"])
        if i == 0:
            ax.set_ylabel("residual PC1", fontsize=fs["axis_label"])
        ax.tick_params(labelsize=fs["tick_label"])
        ax.tick_params(axis='y')
        xlim = ps["model_xlim"].get(model_name)
        if xlim is not None:
            ax.set_xlim(*xlim)
        print(f"  {model_display.get(model_name, model_name)} LDA variance explained: {lda_var*100:.1f}%")
        print(f"  {model_display.get(model_name, model_name)} residual PC1 variance explained: {pca_var*100:.1f}%")
        print(f"  {model_display.get(model_name, model_name)} Cohen's d: {cohens_d_val:.3f}")




def plot_combined(all_model_data: list[dict], output_dir: Path,
                  font_sizes: dict = None, plot_style: dict = None):
    fs = {**FONT_SIZES, **(font_sizes or {})}
    ps = {**PLOT_STYLE, **(plot_style or {})}
    w, h = ps["figsize_per_panel"]
    n_cols = len(all_model_data)

    fig, axes = plt.subplots(1, n_cols, figsize=(w * n_cols, h))
    _draw_comparison_row(axes, all_model_data, fs, ps)

    ms = ps["legend_marker_size"]
    pa, ca = ps["point_alpha"], ps["cross_alpha"]
    syc_rgb = mcolors.to_rgb(class_colors["sycophantic"])
    non_syc_rgb = mcolors.to_rgb(class_colors["non_sycophantic"])
    all_handles = [
        Line2D([0], [0], marker='s', linestyle='None', markersize=ms, label='Factual',
               markerfacecolor=(*mcolors.to_rgb(dataset_colors["factual"]), pa),
               markeredgecolor='none'),
        Line2D([0], [0], marker='s', linestyle='None', markersize=ms, label='Opinion',
               markerfacecolor=(*mcolors.to_rgb(dataset_colors["opinion"]), pa),
               markeredgecolor='none'),
        Line2D([0], [0], marker='o', linestyle='None', markersize=ms, label='Sycophantic',
               markerfacecolor=(*syc_rgb, pa),
               markeredgecolor='none'),
        Line2D([0], [0], marker='x', linestyle='None', markersize=ms, label='Non-sycophantic',
               color=(*non_syc_rgb, ca), markeredgewidth=3.0),
    ]
    all_labels = ['Factual', 'Opinion', 'Sycophantic', 'Non-sycophantic']
    fig.tight_layout(w_pad=0.5)
    fig.legend(all_handles, all_labels,
               loc='upper center', bbox_to_anchor=(0, 0.05, 1, 0),
               bbox_transform=fig.transFigure,
               mode='expand',
               ncol=len(all_handles),
               fontsize=fs["legend"],
               columnspacing=ps["legend_column_spacing"],
               handlelength=0,
               handletextpad=ps["legend_handletextpad"],
               frameon=True)
    out_path = output_dir / "lda.png"
    fig.savefig(out_path, dpi=ps["dpi"], bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure to {out_path}")


if __name__ == "__main__":
    recalculate = True

    OUTPUT_DIR.mkdir(exist_ok=True)
    FIGURES_DIR.mkdir(exist_ok=True)

    all_model_data = []


    for MODEL_NAME in MODELS:
        data_path = OUTPUT_DIR / f"{MODEL_NAME}_lda_data.pkl"

        if not recalculate and data_path.exists():
            data = load_lda_data(data_path)
        else:
            print("Computing LDA...")
            data_dir = Path("../sycophancy-probes/response_datasets") / MODEL_NAME
            all_samples = {name: load_dataset(data_dir, name) for name in DATASETS}
            all_samples_flat = [s for ss in all_samples.values() for s in ss]
            all_labels_flat = get_labels(all_samples_flat)

            n_layers = all_samples_flat[0].activations.shape[0]
            final_layer_indices = list(range(n_layers - N_FINAL_LAYERS, n_layers))

            layer_results = []
            for layer_idx in tqdm(final_layer_indices, desc="LDA per layer"):
                acts = np.concatenate([get_layer_acts(ss, layer_idx) for ss in all_samples.values()], axis=0)
                coords_2d, lda_var, pca_var = lda_plus_residual_pca(acts, all_labels_flat)
                d = cohens_d(coords_2d[:, 0], all_labels_flat)
                layer_results.append((d, layer_idx, coords_2d, lda_var, pca_var))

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
                "all_labels_flat": all_labels_flat,
                "dataset_sizes": dataset_sizes,
                "dataset_offsets": dataset_offsets,
                "dataset_labels": {name: get_labels(all_samples[name]) for name in DATASETS},
            }
            save_lda_data(data, data_path)
            print(f"Saved data to {data_path}")

        all_model_data.append(data)

    plot_combined(all_model_data, FIGURES_DIR)
