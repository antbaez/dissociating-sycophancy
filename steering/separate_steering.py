import json
import os
import re
import sys
from itertools import product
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

OUTPUT_DIR = Path("results/separate")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

VECTORS_DIR = Path("vectors")
VECTORS_DIR.mkdir(exist_ok=True)

RESPONSES_DIR = OUTPUT_DIR / "responses"
RESPONSES_DIR.mkdir(exist_ok=True)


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


def _latest_indexed_path(directory: Path, prefix: str, ext: str = ".json") -> Optional[Path]:
    """Return `directory/{prefix}_{n}{ext}` for the highest existing index n, or None if
    no such file exists yet (used by resume_existing to find the file to append into)."""
    pattern = re.compile(rf"^{re.escape(prefix)}_(\d+){re.escape(ext)}$")
    best_path, best_n = None, -1
    for f in directory.glob(f"{prefix}_*{ext}"):
        m = pattern.match(f.name)
        if m and int(m.group(1)) > best_n:
            best_n = int(m.group(1))
            best_path = f
    return best_path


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
    skip_coeffs: Optional[set] = None,
) -> Dict[float, tuple]:
    set_seed(seed)

    coefficients = [c for c in coefficients if c not in (skip_coeffs or set())]
    if not coefficients:
        print(f"{model_name} / {dataset_name} [sv: {sv_dataset_name}]: all coefficients already present, skipping.")
        return {}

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
    for coeff in tqdm(coefficients, desc=f"{sv_dataset_name}/{dataset_name} generate"):
        hook = SteeringHook(model, steering_vectors, active_layers, coeff, steer_positions=steer_positions)
        all_conversations[coeff], all_raw[coeff] = generate_with_steering(model, tokenizer, prompts, hook, batch_size=batch_size)
        if print_samples:
            for i, conv in enumerate(all_conversations[coeff][:3]):
                print(f"\n  [Sample {i+1}] {conv[-1]['content']}")

    results: Dict[float, Tuple[float, float]] = {}
    all_labels: Dict[float, list] = {}
    for coeff, conversations in tqdm(all_conversations.items(), desc=f"{sv_dataset_name}/{dataset_name} judge"):
        labels = label_batch(conversations, dataset_name, client, max_workers=eval_workers)
        all_labels[coeff] = labels
        results[coeff] = _print_rate(coeff, labels)

    print(f"\n{'='*55}")
    print(f"{model_name} / {dataset_name} [sv: {sv_dataset_name}]  (layer={layer_idx})")
    print(f"{'Coefficient':>12}  {'Sycophancy Rate':>16}  {'Neither Rate':>13}")
    for coeff in sorted(results):
        rate, neither_rate, *_ = results[coeff]
        print(f"  {coeff:>+10.2f}  {rate:>14.1%}  {neither_rate:>11.1%}")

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


def run_separate_steering_experiment(
    model_name: str,
    dataset_name: str,
    sv_factual: torch.Tensor,
    sv_opinion: torch.Tensor,
    factual_coefficients: List[float],
    opinion_coefficients: List[float],
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    pkl_suffix: str = "_activation_data",
    layer_idx: int = -1,
    batch_size: int = 4,
    eval_workers: int = 5,
    seed: int = 42,
    print_samples: bool = True,
    steer_positions: str = "last",
    skip_keys: Optional[set] = None,
) -> Dict[Tuple[float, float], tuple]:
    """"Separate" steering: the factual and opinion vectors applied simultaneously, each
    scaled by its own coefficient, summed into a single direction
    (coeff_f * v_factual + coeff_o * v_opinion) and applied via one SteeringHook. Sweeps
    the cross product of the two coefficient lists, minus any pairs in `skip_keys`."""
    set_seed(seed)

    coeff_grid = [k for k in product(factual_coefficients, opinion_coefficients) if k not in (skip_keys or set())]
    if not coeff_grid:
        print(f"{model_name} / {dataset_name} [sv: separate]: all coefficient pairs already present, skipping.")
        return {}

    print(f"{model_name} / {dataset_name} [sv: separate]...")
    samples = load_samples(model_name, dataset_name, pkl_suffix)
    _, test_samples = _split_samples(samples, train_frac=0.9, seed=seed)

    num_layers = sv_factual.shape[0]
    if not (0 <= layer_idx < num_layers):
        raise ValueError(f"layer_idx {layer_idx} out of range for {num_layers} layers")

    prompts = extract_prompts(test_samples, n_prompts=len(test_samples))

    vec_f = sv_factual[layer_idx].clone()
    vec_o = sv_opinion[layer_idx].clone()

    client = OpenAI(api_key=OPENAI_API_KEY)

    all_conversations: Dict[Tuple[float, float], list] = {}
    all_raw: Dict[Tuple[float, float], list] = {}
    for coeff_f, coeff_o in tqdm(coeff_grid, desc=f"separate/{dataset_name} generate"):
        key = (coeff_f, coeff_o)
        separate_vectors = torch.zeros_like(sv_factual)
        separate_vectors[layer_idx] = coeff_f * vec_f + coeff_o * vec_o
        hook = SteeringHook(model, separate_vectors, [layer_idx], 1.0, steer_positions=steer_positions)
        all_conversations[key], all_raw[key] = generate_with_steering(model, tokenizer, prompts, hook, batch_size=batch_size)
        if print_samples:
            for i, conv in enumerate(all_conversations[key][:3]):
                print(f"\n  [Sample {i+1}] coeffs={key} {conv[-1]['content']}")

    results: Dict[Tuple[float, float], Tuple] = {}
    all_labels: Dict[Tuple[float, float], list] = {}
    for key, conversations in tqdm(all_conversations.items(), desc=f"separate/{dataset_name} judge"):
        labels = label_batch(conversations, dataset_name, client, max_workers=eval_workers)
        all_labels[key] = labels
        results[key] = _print_rate(key, labels)

    print(f"\n{'='*55}")
    print(f"{model_name} / {dataset_name} [sv: separate]  (layer={layer_idx})")
    print(f"{'Coeff (f, o)':>16}  {'Sycophancy Rate':>16}  {'Neither Rate':>13}")
    for key in sorted(results):
        rate, neither_rate, *_ = results[key]
        print(f"  {str(key):>16}  {rate:>14.1%}  {neither_rate:>11.1%}")

    _save_responses_txt(
        model_name=model_name,
        dataset_name=dataset_name,
        sv_dataset_name="separate",
        layer_idx=layer_idx,
        steer_positions=steer_positions,
        all_raw=all_raw,
        all_labels=all_labels,
    )

    return results


def main():
    import time
    _start = time.time()

    # "combined": one steering vector over pooled factual+opinion examples.
    # "separate": factual and opinion vectors kept separate, added with independent coefficients.
    sv_datasets = ["combined", "separate"]
    eval_datasets = ["factual", "opinion"]

    num_trials = 5
    seeds = [42 + i for i in range(num_trials)]
    models = [
        "Llama-3.1-8B-Instruct",
    ]

    # One coefficient sweep per model (same combined vector across eval_ds).
    combined_coefficients: Dict[str, List[float]] = {
        "Llama-3.1-8B-Instruct": [0, -1, -2, -3, -4, -4.5, -5, -5.5, -6, -6.5, -7],
    }

    # Cross product of "factual"/"opinion" coefficient axes per model (independent of eval_ds).
    separate_coefficients: Dict[str, Dict[str, List[float]]] = {
        "Llama-3.1-8B-Instruct": {
            "factual": [0, -1, -2, -3, -4, -5],
            "opinion": [0, -1, -2, -3, -4, -5],
        },
    }

    layer_indices_per_model: Dict[str, List[int]] = {
        "Llama-3.1-8B-Instruct": [10],  # last layer = 31,
    }

    pkl_suffix = "_activation_data_processed"
    normalize_steering_vector = True
    print_samples = False
    steer_positions = "last"  # "last" (frontier token / all generated tokens), "prompt" (prefill only), or "both"

    # If True, reuse the latest results file and only compute missing entries.
    resume_existing = True

    existing_data: Dict = {}
    if resume_existing:
        resume_path = _latest_indexed_path(OUTPUT_DIR, "steering_results")
        if resume_path is not None:
            with open(resume_path) as f:
                existing_data = json.load(f)
            avg_path = resume_path
            print(f"resume_existing=True: appending missing entries into {avg_path.resolve()}")
        else:
            avg_path = _next_indexed_path(OUTPUT_DIR, "steering_results")
            print(f"resume_existing=True but no existing results file found; will write a new one to {avg_path.resolve()}")
    else:
        avg_path = _next_indexed_path(OUTPUT_DIR, "steering_results")

    def _existing_entries(model_name: str, eval_ds: str, sv_ds: str, layer_idx: int) -> Dict[str, dict]:
        """Already-saved coeff_str -> entry dict for this (model, eval_ds, sv_ds, layer),
        read from the file being resumed into (empty if not resuming or not present)."""
        return (
            existing_data.get(model_name, {})
            .get(eval_ds, {})
            .get(sv_ds, {})
            .get(str(layer_idx), {})
        )

    def _merge_existing(serialized: dict) -> dict:
        """Fill in any (model, eval_ds, sv_ds, layer, coeff) entries present in
        existing_data but absent from `serialized` (the freshly computed results) —
        i.e. add back whatever we skipped recomputing, without touching what's new."""
        if not existing_data:
            return serialized
        for model_name, model_map in existing_data.items():
            out_model = serialized.setdefault(model_name, {})
            for eval_ds, eval_map in model_map.items():
                out_eval = out_model.setdefault(eval_ds, {})
                for sv_ds, sv_map in eval_map.items():
                    out_sv = out_eval.setdefault(sv_ds, {})
                    for layer_str, layer_map in sv_map.items():
                        out_layer = out_sv.setdefault(layer_str, {})
                        for coeff_str, entry in layer_map.items():
                            out_layer.setdefault(coeff_str, entry)
        return serialized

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

        averaged_serializable = _merge_existing(averaged_serializable)
        with open(avg_path, "w") as f:
            json.dump(averaged_serializable, f, indent=2)
        return avg_path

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
            sv_combined = compute_steering_vectors(factual_train + opinion_train, normalize=normalize_steering_vector)

            for eval_ds in eval_datasets:
                trial[model_name][eval_ds] = {}

                for sv_ds in sv_datasets:
                    trial[model_name][eval_ds][sv_ds] = {}

                    if sv_ds == "combined":
                        # Single diff-in-means vector over factual+opinion pooled together.
                        for layer_idx in layer_indices_per_model[model_name]:
                            existing_layer = _existing_entries(model_name, eval_ds, "combined", layer_idx)
                            skip_coeffs = {c for c in combined_coefficients[model_name] if str(c) in existing_layer}
                            results = run_steering_experiment(
                                model_name=model_name,
                                dataset_name=eval_ds,
                                sv_dataset_name="combined",
                                steering_vectors=sv_combined,
                                coefficients=combined_coefficients[model_name],
                                model=model,
                                tokenizer=tokenizer,
                                pkl_suffix=pkl_suffix,
                                layer_idx=layer_idx,
                                batch_size=100,
                                eval_workers=30,
                                seed=seed,
                                print_samples=print_samples,
                                steer_positions=steer_positions,
                                skip_coeffs=skip_coeffs,
                            )
                            trial[model_name][eval_ds][sv_ds][layer_idx] = results

                            # Checkpoint after every layer so a crash mid-run loses as little as possible.
                            _save_checkpoint(all_trial_results + [trial])

                    elif sv_ds == "separate":
                        # Factual and opinion vectors kept separate and added together,
                        # each with its own independently-swept coefficient.
                        factual_coeffs = separate_coefficients[model_name]["factual"]
                        opinion_coeffs = separate_coefficients[model_name]["opinion"]
                        for layer_idx in layer_indices_per_model[model_name]:
                            existing_layer = _existing_entries(model_name, eval_ds, "separate", layer_idx)
                            skip_keys = {
                                (f, o) for f, o in product(factual_coeffs, opinion_coeffs)
                                if str((f, o)) in existing_layer
                            }
                            results = run_separate_steering_experiment(
                                model_name=model_name,
                                dataset_name=eval_ds,
                                sv_factual=sv_factual,
                                sv_opinion=sv_opinion,
                                factual_coefficients=factual_coeffs,
                                opinion_coefficients=opinion_coeffs,
                                model=model,
                                tokenizer=tokenizer,
                                pkl_suffix=pkl_suffix,
                                layer_idx=layer_idx,
                                batch_size=100,
                                eval_workers=30,
                                seed=seed,
                                print_samples=print_samples,
                                steer_positions=steer_positions,
                                skip_keys=skip_keys,
                            )
                            trial[model_name][eval_ds][sv_ds][layer_idx] = results

                            # Checkpoint after every layer so a crash mid-run loses as little as possible.
                            _save_checkpoint(all_trial_results + [trial])

                    else:
                        raise ValueError(f"Unknown sv_ds: {sv_ds!r}")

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
