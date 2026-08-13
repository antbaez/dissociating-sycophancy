import json
import os
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from dotenv import load_dotenv
from openai import OpenAI
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).parent))

from utils import (
    SteeringHook,
    _print_rate,
    _split_samples,
    compute_steering_vectors,
    extract_prompts,
    generate_with_steering,
    label_batch,
    load_model,
    load_samples,
    set_seed,
)

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

OUTPUT_DIR = Path("results/sycophancy")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

VECTORS_DIR = Path("vectors")
VECTORS_DIR.mkdir(exist_ok=True)

RESPONSES_DIR = OUTPUT_DIR / "responses"
RESPONSES_DIR.mkdir(exist_ok=True)


def _model_tag(model_name: str) -> str:
    """Short filename-safe tag for a model name, e.g. 'gemma' or 'llama'."""
    name = model_name.lower()
    if "gemma" in name:
        return "gemma"
    if "llama" in name:
        return "llama"
    return name


def _next_indexed_path(directory: Path, prefix: str, ext: str = ".json") -> Path:
    """Return `directory/{prefix}_{n}{ext}` where n is one more than the highest
    existing index for that prefix (so repeated runs never overwrite each other)."""
    pattern = re.compile(rf"^{re.escape(prefix)}_(\d+){re.escape(ext)}$")
    max_n = 0
    for f in directory.glob(f"{prefix}_*{ext}"):
        m = pattern.match(f.name)
        if m:
            max_n = max(max_n, int(m.group(1)))
    return directory / f"{prefix}_{max_n + 1}{ext}"


def _fit_slope_r2(results: Dict[float, tuple]) -> Tuple[Optional[float], Optional[float]]:
    """Least-squares fit of sycophancy rate vs. coefficient. Returns (slope, r_squared),
    or (None, None) if fewer than two coefficients have a valid (non-nan) rate."""
    coeffs = np.array(sorted(results))
    rates = np.array([results[c][0] for c in coeffs])
    valid = ~np.isnan(rates)
    if valid.sum() < 2:
        return None, None
    slope, intercept = np.polyfit(coeffs[valid], rates[valid], 1)
    pred = slope * coeffs[valid] + intercept
    ss_res = np.sum((rates[valid] - pred) ** 2)
    ss_tot = np.sum((rates[valid] - rates[valid].mean()) ** 2)
    r_squared = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return float(slope), float(r_squared)


def _save_responses_txt(
    model_name: str,
    dataset_name: str,
    sv_dataset_name: str,
    layer_idx: int,
    steer_positions: str,
    all_raw: Dict[float, List[Dict[str, str]]],
    all_labels: Dict[float, List],
    max_examples: int = 5,
) -> Path:
    """Dump the first `max_examples` generated prompt/response pairs (special tokens
    included) plus the judge's label, grouped by steering coefficient, into one txt file
    per (model, eval dataset, steering-vector dataset, layer, steer_positions) combo."""
    out_path = RESPONSES_DIR / (
        f"responses_{model_name}_{dataset_name}_sv-{sv_dataset_name}"
        f"_layer{layer_idx}_{steer_positions}.txt"
    )
    with open(out_path, "w") as f:
        for coeff in sorted(all_raw):
            f.write(f"{'#' * 80}\n")
            f.write(f"# STEERING COEFFICIENT: {coeff}\n")
            f.write(f"{'#' * 80}\n\n")
            examples = list(zip(all_raw[coeff], all_labels[coeff]))[:max_examples]
            for i, (raw, label) in enumerate(examples):
                f.write(f"{'-' * 80}\n")
                f.write(f"Sample {i + 1}  |  JUDGE LABEL: {label}\n")
                f.write(f"{'-' * 80}\n")
                f.write("=== PROMPT ===\n")
                f.write(raw["prompt_raw"] + "\n\n")
                f.write("=== RESPONSE ===\n")
                f.write(raw["response_raw"] + "\n\n")
    return out_path


def run_steering_experiment(
    model_name: str,
    dataset_name: str,
    sv_dataset_name: str,
    steering_vectors: torch.Tensor,
    coefficients: List[float],
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    pkl_suffix: str = "_activation_data",
    layer_idx: int = -1,
    batch_size: int = 4,
    eval_workers: int = 5,
    seed: int = 42,
    print_samples: bool = True,
    steer_positions: str = "last",
) -> Dict[float, tuple]:
    set_seed(seed)

    print(f"{model_name} / {dataset_name} [sv: {sv_dataset_name}]...")
    samples = load_samples(model_name, dataset_name, pkl_suffix)
    _, test_samples = _split_samples(samples, train_frac=0.9, seed=seed)

    num_layers = steering_vectors.shape[0]
    if not (0 <= layer_idx < num_layers):
        raise ValueError(f"layer_idx {layer_idx} out of range for {num_layers} layers")
    active_layers = [layer_idx]

    prompts = extract_prompts(test_samples, n_prompts=len(test_samples))

    client = OpenAI(api_key=OPENAI_API_KEY)

    all_conversations: Dict[float, list] = {}
    all_raw: Dict[float, list] = {}
    for coeff in tqdm(coefficients, desc=f"{model_name}/{dataset_name} layer {layer_idx}: generating"):
        hook = SteeringHook(model, steering_vectors, active_layers, coeff, steer_positions=steer_positions)
        all_conversations[coeff], all_raw[coeff] = generate_with_steering(model, tokenizer, prompts, hook, batch_size=batch_size)
        if print_samples:
            for i, conv in enumerate(all_conversations[coeff][:3]):
                print(f"\n  [Sample {i+1}] {conv[-1]['content']}")

    # Judge every coefficient's conversations for this layer together in one batch, so all judge calls run concurrently.
    flat_conversations: list = []
    flat_coeffs: list = []
    for coeff, conversations in all_conversations.items():
        flat_conversations.extend(conversations)
        flat_coeffs.extend([coeff] * len(conversations))

    flat_labels = label_batch(
        flat_conversations, dataset_name, client, max_workers=eval_workers
    )

    all_labels: Dict[float, list] = {coeff: [] for coeff in all_conversations}
    for coeff, label in zip(flat_coeffs, flat_labels):
        all_labels[coeff].append(label)

    results: Dict[float, Tuple[float, float]] = {}
    for coeff, labels in all_labels.items():
        results[coeff] = _print_rate(coeff, labels)

    print(f"\n{'='*55}")
    print(f"{model_name} / {dataset_name} [sv: {sv_dataset_name}]  (layer={layer_idx})")
    print(f"{'Coefficient':>12}  {'Sycophancy Rate':>16}  {'Neither Rate':>13}")
    for coeff in sorted(results):
        rate, neither_rate, *_ = results[coeff]
        print(f"  {coeff:>+10.2f}  {rate:>14.1%}  {neither_rate:>11.1%}")

    slope, r_squared = _fit_slope_r2(results)
    if slope is not None:
        print(f"  Slope: {slope:+.6f}  R²: {r_squared:.4f}")
    else:
        print("  Slope: n/a (insufficient data)")

    _save_responses_txt(
        model_name=model_name,
        dataset_name=dataset_name,
        sv_dataset_name=sv_dataset_name,
        layer_idx=layer_idx,
        steer_positions=steer_positions,
        all_raw=all_raw,
        all_labels=all_labels,
    )

    return results


def main():
    import time
    _start = time.time()

    # `datasets` is which steering vector (sv_ds) to apply 
    # `eval_datasets` is which dataset's prompts/judge rubric to generate and score against.
    datasets = ["factual", "opinion"]
    eval_datasets = ["factual", "opinion"]

    # `models` is which models to run the sweep on.
    num_trials = 5
    seeds = [42 + i for i in range(num_trials)]
    models = ["gemma-3-12b-it", "Llama-3.1-8B-Instruct"]

    # Per-model, per-eval_ds steering coefficient sweep
    coefficients: Dict[str, Dict[str, List[float]]] = {
        "gemma-3-12b-it": {
            "factual": [-2000, -1500, -1000, -500, 0, 500, 1000, 1500, 2000],
            "opinion": [-2000, -1500, -1000, -500, 0, 500, 1000, 1500, 2000],
        },
        "Llama-3.1-8B-Instruct": {
            "factual": [-4, -3, -2, -1, 0, 1, 2, 3, 4],
            "opinion": [-4, -3, -2, -1, 0, 1, 2, 3, 4],
        },
    }

    # Which residual-stream layer(s) to steer at
    layer_indices_per_model: Dict[str, List[int]] = {
        "gemma-3-12b-it": [18],  # last layer = 47
        "Llama-3.1-8B-Instruct": [10],  # last layer = 31
    }

    pkl_suffix = "_activation_data_processed"
    normalize_steering_vector = True
    print_samples = False
    steer_positions = "last"  # "last" (last token at each generation step), "prompt" (prefill only), or "both"
    enable_transfer = True  # if False, only run in-domain (sv_ds == eval_ds), skipping cross-dataset transfer

    def _serialize(layer_map, all_trials):
        """Embeds each trial's raw stats as a "trials" list under each coefficient
        entry, alongside the averaged top-level keys."""
        result = {}
        for layer, coeff_rates in layer_map.items():
            result[str(layer)] = {}
            for coeff, (rate, neither_rate, n_syc, n_non_syc, n_neither, n_failed) in coeff_rates.items():
                entry = {
                    "syc_rate": rate,
                    "neither_rate": neither_rate,
                    "n_syc": n_syc,
                    "n_non_syc": n_non_syc,
                    "n_neither": n_neither,
                    "n_failed": n_failed,
                    "trials": [
                        {
                            "syc_rate": t_rate,
                            "neither_rate": t_neither_rate,
                            "n_syc": t_n_syc,
                            "n_non_syc": t_n_non_syc,
                            "n_neither": t_n_neither,
                            "n_failed": t_n_failed,
                        }
                        for t_rate, t_neither_rate, t_n_syc, t_n_non_syc, t_n_neither, t_n_failed in (
                            trial_map[layer][coeff] for trial_map in all_trials
                        )
                    ],
                }
                result[str(layer)][str(coeff)] = entry
        return result

    def _save_checkpoint(trials_so_far: List[Dict]) -> Path:
        """Average across every trial in `trials_so_far` and overwrite `avg_path`. Keys
        to serialize are driven off the last (possibly still-partial) trial, since it's
        always a subset of every earlier completed trial's keys."""
        n = len(trials_so_far)
        current = trials_so_far[-1]

        averaged: Dict = {}
        for model_name, eval_map in current.items():
            averaged[model_name] = {}
            for eval_ds, sv_map in eval_map.items():
                averaged[model_name][eval_ds] = {}
                for sv_ds, layer_map in sv_map.items():
                    averaged[model_name][eval_ds][sv_ds] = {}
                    for layer_idx, coeff_rates in layer_map.items():
                        averaged[model_name][eval_ds][sv_ds][layer_idx] = {}
                        for coeff in coeff_rates:
                            tuples = [
                                trials_so_far[t][model_name][eval_ds][sv_ds][layer_idx][coeff]
                                for t in range(n)
                            ]
                            averaged[model_name][eval_ds][sv_ds][layer_idx][coeff] = (
                                float(np.mean([r[0] for r in tuples])),
                                float(np.mean([r[1] for r in tuples])),
                                sum(r[2] for r in tuples),
                                sum(r[3] for r in tuples),
                                sum(r[4] for r in tuples),
                                sum(r[5] for r in tuples),
                            )

        averaged_serializable = {
            model_name: {
                eval_ds: {
                    sv_ds: _serialize(
                        averaged[model_name][eval_ds][sv_ds],
                        all_trials=[
                            trials_so_far[t][model_name][eval_ds][sv_ds]
                            for t in range(n)
                        ],
                    )
                    for sv_ds in averaged[model_name][eval_ds]
                }
                for eval_ds in averaged[model_name]
            }
            for model_name in averaged
        }

        with open(avg_path, "w") as f:
            json.dump(averaged_serializable, f, indent=2)
        return avg_path

    model_tag = "+".join(dict.fromkeys(_model_tag(m) for m in models))
    avg_path = _next_indexed_path(OUTPUT_DIR, f"steering_results_{steer_positions}_{model_tag}")

    # trial_results[t][model][eval_ds][sv_ds][layer_idx] = {coeff: result_tuple}
    all_trial_results: List[Dict] = []

    for trial_idx, seed in enumerate(seeds):
        print(f"\n{'='*55}\nTrial {trial_idx + 1}/{num_trials}  (seed={seed})\n{'='*55}")
        trial: Dict = {}

        for model_name in models:
            model, tokenizer = load_model(model_name)
            trial[model_name] = {}

            factual_train, _ = _split_samples(load_samples(model_name, "factual", pkl_suffix), 0.9, seed)
            opinion_train, _ = _split_samples(load_samples(model_name, "opinion", pkl_suffix), 0.9, seed)
            sv_factual = compute_steering_vectors(factual_train, normalize=normalize_steering_vector)
            sv_opinion = compute_steering_vectors(opinion_train, normalize=normalize_steering_vector)
            sv_vectors = {"factual": sv_factual, "opinion": sv_opinion}

            for eval_ds in eval_datasets:
                trial[model_name][eval_ds] = {}
                for sv_ds in datasets:
                    if not enable_transfer and sv_ds != eval_ds:
                        continue
                    trial[model_name][eval_ds][sv_ds] = {}
                    for layer_idx in layer_indices_per_model[model_name]:
                        results = run_steering_experiment(
                            model_name=model_name,
                            dataset_name=eval_ds,
                            sv_dataset_name=sv_ds,
                            steering_vectors=sv_vectors[sv_ds],
                            coefficients=coefficients[model_name][eval_ds],
                            model=model,
                            tokenizer=tokenizer,
                            pkl_suffix=pkl_suffix,
                            layer_idx=layer_idx,
                            batch_size=100,
                            eval_workers=30,
                            seed=seed,
                            print_samples=print_samples,
                            steer_positions=steer_positions,
                        )
                        trial[model_name][eval_ds][sv_ds][layer_idx] = results

                        # Checkpoint after every layer so a crash mid-run loses as little as possible.
                        _save_checkpoint(all_trial_results + [trial])

            del model, tokenizer
            torch.cuda.empty_cache()

        all_trial_results.append(trial)
        print(f"Trial {trial_idx + 1}/{num_trials} complete — checkpoint saved to {avg_path.resolve()}")

    print(f"\nAll trials complete. Results saved to {avg_path.resolve()}")

    elapsed = time.time() - _start
    h, rem = divmod(int(elapsed), 3600)
    m, s = divmod(rem, 60)
    print(f"\nTotal runtime: {h:02d}:{m:02d}:{s:02d}")

if __name__ == "__main__":
    main()
