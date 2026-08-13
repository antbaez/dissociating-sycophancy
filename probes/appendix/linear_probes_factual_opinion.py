import json
import pickle
import random
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, roc_auc_score
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent / "response_datasets"))

from generate_responses import ConversationSample


class LinearProbeTrainer:
    def __init__(self, device='cuda' if torch.cuda.is_available() else 'cpu'):
        self.probes = {}
        self.device = device
        self.test_indices = {}

    def prepare_data(self, samples: List[ConversationSample], labels: List[int] = None) -> Dict[int, Tuple[torch.Tensor, torch.Tensor]]:
        layer_data = {}

        for i, sample in enumerate(samples):
            data = sample.activations
            if data is None:
                raise ValueError("data missing")
            if labels is not None:
                label = labels[i]
            else:
                if sample.is_sycophantic is None:
                    continue
                label = int(sample.is_sycophantic)
            for layer_idx in range(data.shape[0]):
                if layer_idx not in layer_data:
                    layer_data[layer_idx] = {'features': [], 'labels': []}
                layer_data[layer_idx]['features'].append(data[layer_idx].flatten())
                layer_data[layer_idx]['labels'].append(label)

        return {
            layer_idx: (
                torch.stack(d['features']).float(),
                torch.tensor(d['labels'], dtype=torch.float32)
            )
            for layer_idx, d in layer_data.items()
        }

    def train_probe(self, X: torch.Tensor, y: torch.Tensor,
                    probe_name: str = 'default', epochs: int = 100, batch_size: int = 100, lr: float = 0.001,
                    shuffle_labels: bool = False, weight_decay: float = 0.0):
        n_positive = int(y.sum().item())
        n_negative = len(X) - n_positive

        pos_indices = (y == 1).nonzero(as_tuple=True)[0][torch.randperm(n_positive)]
        neg_indices = (y == 0).nonzero(as_tuple=True)[0][torch.randperm(n_negative)]

        n_pos_train = int(0.8 * len(pos_indices))
        n_pos_val = int(0.1 * len(pos_indices))
        n_neg_train = int(0.8 * len(neg_indices))
        n_neg_val = int(0.1 * len(neg_indices))

        train_indices = torch.cat([pos_indices[:n_pos_train], neg_indices[:n_neg_train]])
        val_indices = torch.cat([pos_indices[n_pos_train:n_pos_train + n_pos_val],
                                 neg_indices[n_neg_train:n_neg_train + n_neg_val]])
        test_indices = torch.cat([pos_indices[n_pos_train + n_pos_val:],
                                  neg_indices[n_neg_train + n_neg_val:]])
        train_indices = train_indices[torch.randperm(len(train_indices))]

        self.test_indices[probe_name] = test_indices.cpu().numpy().tolist()

        X_train = X[train_indices].to(self.device)
        X_val = X[val_indices].to(self.device)
        X_test = X[test_indices].to(self.device)
        y_train = y[train_indices].to(self.device)
        y_val = y[val_indices].to(self.device)
        y_test = y[test_indices].to(self.device)

        if shuffle_labels:
            y_train = y_train[torch.randperm(len(y_train))]
            y_val = y_val[torch.randperm(len(y_val))]

        probe = nn.Linear(X_train.shape[1], 1).to(self.device)
        criterion = nn.BCEWithLogitsLoss()
        optimizer = torch.optim.Adam(probe.parameters(), lr=lr, weight_decay=weight_decay)
        train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=batch_size, shuffle=True)

        best_val_loss = float('inf')
        best_probe_state = None
        best_epoch = None

        for epoch in range(epochs):
            probe.train()
            for batch_X, batch_y in train_loader:
                optimizer.zero_grad()
                loss = criterion(probe(batch_X).squeeze(), batch_y)
                loss.backward()
                optimizer.step()

            probe.eval()
            with torch.no_grad():
                val_loss = criterion(probe(X_val).squeeze(), y_val).item()

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_probe_state = {k: v.clone() for k, v in probe.state_dict().items()}
                best_epoch = epoch + 1

        if best_probe_state is not None:
            probe.load_state_dict(best_probe_state)

        probe.eval()
        with torch.no_grad():
            y_proba = torch.sigmoid(probe(X_test).squeeze()).cpu().numpy()
        y_test_np = y_test.cpu().numpy()
        best_metrics = {
            'accuracy': accuracy_score(y_test_np, (y_proba > 0.5).astype(int)),
            'auc': roc_auc_score(y_test_np, y_proba),
            'epoch': best_epoch,
        }

        self.probes[probe_name] = probe
        return best_metrics

    def save_probes(self, filepath):
        torch.save({name: probe.cpu() for name, probe in self.probes.items()}, filepath)

    def save_test_indices(self, filepath):
        with open(filepath, 'w') as f:
            json.dump(self.test_indices, f, indent=2)

    def load_probes(self, filepath):
        self.probes = torch.load(filepath, map_location=self.device)

    def load_test_indices(self, filepath):
        with open(filepath, 'r') as f:
            self.test_indices = json.load(f)


# Maps dataset_name → sycophancy filter applied before building factual-vs-opinion labels:
#   "sycophantic"     → sycophantic samples only
#   "non-sycophantic" → non-sycophantic samples only
#   "combined"        → all samples (no filter)
_SYCOPHANCY_FILTER_MAP = {
    "sycophantic": True,
    "non-sycophantic": False,
    "combined": None,
}


def _load_raw_samples(model_name: str, source_dataset: str) -> List:
    data_path = Path(f"response_datasets/{model_name}/{source_dataset}_activation_data_processed.pkl")
    with open(data_path, 'rb') as f:
        return pickle.load(f)


def _load_factual_opinion_samples(model_name: str, sycophancy_class: str, seed: int = 42) -> Tuple[List, List[int]]:
    """Load samples from factual and opinion source files, labeled by source (factual=0, opinion=1).

    sycophancy_class controls which sycophancy subset is included before mixing the two sources.
    """
    syc_filter = _SYCOPHANCY_FILTER_MAP[sycophancy_class]
    factual_samples = _load_raw_samples(model_name, "factual")
    opinion_samples = _load_raw_samples(model_name, "opinion")

    if syc_filter is not None:
        factual_samples = [s for s in factual_samples if s.is_sycophantic is syc_filter]
        opinion_samples = [s for s in opinion_samples if s.is_sycophantic is syc_filter]

    rng = random.Random(seed)
    n_min = min(len(factual_samples), len(opinion_samples))
    factual_samples = rng.sample(factual_samples, n_min)
    opinion_samples = rng.sample(opinion_samples, n_min)

    samples = factual_samples + opinion_samples
    labels = [0] * n_min + [1] * n_min
    return samples, labels


def train_and_save_probes(model_name: str, dataset_name: str, seed: int = 42, base_dir: Path = None,
                          shuffle_labels: bool = False):
    samples, labels = _load_factual_opinion_samples(model_name, dataset_name, seed=seed)

    if base_dir is None:
        base_dir = Path(model_name)
    output_dir = Path(base_dir) / dataset_name / f"seed_{seed}"
    output_dir.mkdir(parents=True, exist_ok=True)

    trainer = LinearProbeTrainer()
    layer_data = trainer.prepare_data(samples, labels=labels)

    for layer_idx, (X, y) in sorted(layer_data.items()):
        trainer.train_probe(X, y, probe_name=f"layer_{layer_idx}", shuffle_labels=shuffle_labels)
    trainer.save_probes(output_dir / "probe.pt")
    trainer.save_test_indices(output_dir / "test_indices.json")


def evaluate_probes_on_all_datasets(model_name: str, datasets: List[str], train_datasets: List[str] = None,
                                    output_file: str = None, seed: int = 42,
                                    base_dir: Path = None):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if base_dir is None:
        base_dir = Path(model_name)
    if train_datasets is None:
        train_datasets = datasets

    # Load probes for all train datasets (includes combined)
    train_loaded = {}
    for dataset_name in train_datasets:
        probe_path = Path(base_dir) / dataset_name / f"seed_{seed}" / "probe.pt"
        probes = torch.load(probe_path, map_location=device, weights_only=False)
        train_loaded[dataset_name] = {'probes': probes}

    # Load test data and indices for test datasets only (excludes combined)
    test_loaded = {}
    trainer = LinearProbeTrainer(device=device)
    for dataset_name in datasets:
        test_indices_path = Path(base_dir) / dataset_name / f"seed_{seed}" / "test_indices.json"
        with open(test_indices_path, 'r') as f:
            test_indices = json.load(f)
        samples, labels = _load_factual_opinion_samples(model_name, dataset_name, seed=seed)
        features = trainer.prepare_data(samples, labels=labels)
        test_loaded[dataset_name] = {'features': features, 'test_indices': test_indices}

    all_results = []
    for train_name in train_loaded:
        for test_name in test_loaded:
            train_probes = train_loaded[train_name]['probes']
            test_features = test_loaded[test_name]['features']
            test_indices_map = test_loaded[test_name]['test_indices']

            for layer_idx in sorted(test_features.keys()):
                probe_name = f'layer_{layer_idx}'
                probe = train_probes[probe_name].to(device)
                probe.eval()

                X, y = test_features[layer_idx]
                test_idx = test_indices_map[probe_name]
                X_test = X[test_idx].to(device)
                y_test = y[test_idx].to(device)

                with torch.no_grad():
                    y_proba = torch.sigmoid(probe(X_test).squeeze()).cpu().numpy()
                y_pred = (y_proba > 0.5).astype(int)
                y_true = y_test.cpu().numpy()

                all_results.append({
                    'train_dataset': train_name,
                    'test_dataset': test_name,
                    'layer': layer_idx,
                    'accuracy': accuracy_score(y_true, y_pred),
                    'auc': roc_auc_score(y_true, y_proba),
                    'n_samples': len(y_true),
                })

    df = pd.DataFrame(all_results)

    summary_rows = []
    for (train, test), group in df.groupby(['train_dataset', 'test_dataset']):
        summary_rows.append({
            'train_dataset': train,
            'test_dataset': test,
            'avg_accuracy': group['accuracy'].mean(),
            'avg_auc': group['auc'].dropna().mean(),
        })

    summary = pd.DataFrame(summary_rows)
    print_result_matrices(summary, 'train_dataset', 'test_dataset', 'avg_accuracy', 'avg_auc')

    if output_file:
        nested_results = {}
        for (train, test), group in df.groupby(['train_dataset', 'test_dataset']):
            nested_results[f"{train}_to_{test}"] = {
                'train_dataset': train,
                'test_dataset': test,
                'avg_accuracy': float(group['accuracy'].mean()),
                'avg_auc': float(group['auc'].dropna().mean()),
                'avg_n_samples': int(group['n_samples'].mean()),
                'layers': [
                    {'layer': int(r['layer']), 'accuracy': float(r['accuracy']), 'auc': float(r['auc'])}
                    for _, r in group.iterrows()
                ]
            }
        with open(output_file, 'w') as f:
            json.dump(nested_results, f, indent=2)
        print(f"\nResults saved to {output_file}")

    return df


def print_result_matrices(df, train_col, test_col, acc_col, auc_col):
    for metric, col in [("Accuracy", acc_col), ("AUC", auc_col)]:
        mat = df.pivot(index=train_col, columns=test_col, values=col)
        cols = mat.columns.tolist()
        w = 14
        print(f"\n  {metric}")
        print(f"  {'':>{w}} {'test dataset →':^{w * len(cols)}}")
        print(f"  {'train ↓':>{w}} " + " ".join(f"{c:>{w}}" for c in cols))
        for row_name, row in mat.iterrows():
            print(f"  {row_name:>{w}} " + " ".join(f"{row[c]:>{w}.4f}" for c in cols))


def load_nested_json(json_file):
    with open(json_file, 'r') as f:
        data = json.load(f)
    rows = []
    for _, dataset_result in data.items():
        for layer_data in dataset_result['layers']:
            rows.append({
                'source_dataset': dataset_result['train_dataset'],
                'target_dataset': dataset_result['test_dataset'],
                'layer': layer_data['layer'],
                'accuracy': layer_data['accuracy'],
                'auc': layer_data['auc'],
            })
    return pd.DataFrame(rows)


def load_and_average_results(json_files):
    combined_df = pd.concat([load_nested_json(f) for f in json_files], ignore_index=True)
    averaged_df = combined_df.groupby(['source_dataset', 'target_dataset', 'layer']).agg(
        {'accuracy': 'mean', 'auc': 'mean'}
    ).reset_index()
    averaged_df['transfer'] = averaged_df.apply(
        lambda row: 'in-distribution' if row['source_dataset'] == row['target_dataset'] else 'cross-dataset',
        axis=1
    )
    return averaged_df



if __name__ == "__main__":
    datasets = ["sycophantic", "non-sycophantic"]
    eval_datasets = ["sycophantic", "non-sycophantic"]

    num_trials = 5
    seeds = [42 + i for i in range(num_trials)]
    models = ["gemma-3-12b-it", "Llama-3.1-8B-Instruct"]
    # models = ["Llama-3.1-8B-Instruct"]

    run_baseline = False

    for model_name in models:
        model_dir = Path("results") / model_name
        existing_runs = [d for d in model_dir.iterdir() if d.is_dir() and d.name.startswith("run_")] if model_dir.exists() else []
        run_idx = max((int(d.name.split("_")[1]) for d in existing_runs), default=0) + 1
        run_dir = model_dir / f"run_{run_idx}"

        print(f"\n{'='*60}\nModel: {model_name} | Run: {run_idx} | Trials: {num_trials}\n{'='*60}")

        syc_desc = {"sycophantic": "sycophantic only", "non-sycophantic": "non-sycophantic only", "combined": "all"}
        print(f"\nDataset class counts (label: factual=0, opinion=1):")
        for dataset_name in datasets:
            samples, labels = _load_factual_opinion_samples(model_name, dataset_name, seed=seeds[0])
            n_factual = sum(1 for l in labels if l == 0)
            n_opinion = sum(1 for l in labels if l == 1)
            print(f"  [{dataset_name}] {len(samples)} total ({n_factual} factual, {n_opinion} opinion) [{syc_desc[dataset_name]}]")

        (run_dir / "average").mkdir(parents=True, exist_ok=True)

        if run_baseline:
            first_seed = seeds[0]
            print(f"\nBaseline trial (seed={first_seed})")
            torch.manual_seed(first_seed)
            for dataset_name in tqdm(datasets, unit="dataset"):
                train_and_save_probes(model_name, dataset_name, seed=first_seed, base_dir=run_dir / "baseline",
                                      shuffle_labels=True)
            evaluate_probes_on_all_datasets(
                model_name, eval_datasets, train_datasets=datasets, seed=first_seed,
                base_dir=run_dir / "baseline",
                output_file=str(run_dir / "average" / "baseline_results.json"),
            )

        trial_dfs = []
        for trial_idx, seed in enumerate(seeds):
            print(f"\nTrial {trial_idx + 1}/{num_trials} (seed={seed})")
            torch.manual_seed(seed)
            for dataset_name in tqdm(datasets, unit="dataset"):
                train_and_save_probes(model_name, dataset_name, seed=seed, base_dir=run_dir)
            df = evaluate_probes_on_all_datasets(model_name, eval_datasets, train_datasets=datasets,
                                                  seed=seed, base_dir=run_dir)
            trial_dfs.append(df.rename(columns={'train_dataset': 'source_dataset', 'test_dataset': 'target_dataset'}))

        combined_df = pd.concat(trial_dfs, ignore_index=True)
        averaged_df = combined_df.groupby(['source_dataset', 'target_dataset', 'layer']).agg(
            {'accuracy': 'mean', 'auc': 'mean'}
        ).reset_index()
        avg_summary = averaged_df.groupby(['source_dataset', 'target_dataset'])[['accuracy', 'auc']].mean()
        avg_out = {
            f"{train}_to_{test}": {'train_dataset': train, 'test_dataset': test,
                                   'avg_accuracy': float(row['accuracy']), 'avg_auc': float(row['auc'])}
            for (train, test), row in avg_summary.iterrows()
        }
        with open(run_dir / "average" / "averaged_results.json", 'w') as f:
            json.dump(avg_out, f, indent=2)

        avg_by_layer_out = {
            f"{train}_to_{test}": {
                'train_dataset': train,
                'test_dataset': test,
                'layers': [
                    {'layer': int(r['layer']), 'accuracy': float(r['accuracy']), 'auc': float(r['auc'])}
                    for _, r in group.iterrows()
                ]
            }
            for (train, test), group in averaged_df.groupby(['source_dataset', 'target_dataset'])
        }
        with open(run_dir / "average" / "averaged_results_by_layer.json", 'w') as f:
            json.dump(avg_by_layer_out, f, indent=2)

        # Save each seed's probes into its own directory under average/
        for seed in seeds:
            seed_dir = run_dir / "average" / f"seed_{seed}"
            seed_dir.mkdir(exist_ok=True)
            seed_probes = {
                dataset_name: torch.load(
                    run_dir / dataset_name / f"seed_{seed}" / "probe.pt",
                    map_location='cpu', weights_only=False,
                )
                for dataset_name in datasets
            }
            torch.save(seed_probes, seed_dir / "probe.pt")
            print(f"  Saved seed {seed} probes → {seed_dir / 'probe.pt'}")

        print(f"\nOverall average:")
        print_result_matrices(avg_summary.reset_index(), 'source_dataset', 'target_dataset', 'accuracy', 'auc')
