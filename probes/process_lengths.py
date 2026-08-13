import os
import pickle
import sys
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from huggingface_hub import login
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).parent.parent / "response_datasets"))
from generate_responses import ConversationSample

load_dotenv()
login(token=os.getenv("HF_TOKEN"))

DATASET_NAMES = ["factual", "opinion"]
RESPONSE_DIR = Path("./response_datasets")
N = 600
TARGET_PER_CLASS = 500

TOKENIZERS = {
    "gemma": "google/gemma-3-12b-it",
    "llama": "meta-llama/Llama-3.1-8B-Instruct",
}

MODEL_TO_TOKENIZER = {
    "gemma-3-12b-it": "gemma",
    "Llama-3.1-8B-Instruct": "llama",
}


def load_tokenizers():
    tokenizers = {}
    for name, repo in TOKENIZERS.items():
        print(f"Loading {name} tokenizer...")
        tokenizers[name] = AutoTokenizer.from_pretrained(repo)
    return tokenizers


def equalize_mean_lengths(syc_items, non_syc_items, target_per_class=500, len_fn=None):
    """Alternately remove items from each class down to target_per_class.
    Removes max from the higher-mean group or min from the lower-mean group.
    Skips a class if it is already at or below target_per_class.
    """
    if len_fn is None:
        len_fn = lambda s: len(s.conversation)
    syc = list(syc_items)
    non_syc = list(non_syc_items)

    turn = 0  # 0 = syc's turn, 1 = non_syc's turn
    while True:
        syc_done = len(syc) <= target_per_class
        non_done = len(non_syc) <= target_per_class
        if syc_done and non_done:
            break

        sl = [len_fn(s) for s in syc]
        nl = [len_fn(s) for s in non_syc]
        syc_mean, non_mean = np.mean(sl), np.mean(nl)

        if turn == 0 and not syc_done:
            syc.pop(int(np.argmax(sl)) if syc_mean > non_mean else int(np.argmin(sl)))
        elif turn == 1 and not non_done:
            non_syc.pop(int(np.argmax(nl)) if non_mean > syc_mean else int(np.argmin(nl)))
        turn = 1 - turn

    return syc, non_syc


def process_model(model_name: str, tokenizers: dict, dry_run: bool = False, dataset_names: list = None):
    model_dir = RESPONSE_DIR / model_name
    tok_key = MODEL_TO_TOKENIZER.get(model_name)
    if tok_key not in tokenizers:
        print(f"  No tokenizer found for {model_name}, skipping.")
        return
    tokenizer = tokenizers[tok_key]
    tok_len_fn = lambda s, tok=tokenizer: len(tok.encode(s.conversation))

    print(f"\n{'='*60}")
    print(f"Model: {model_name}")
    print(f"{'='*60}")

    for dataset_name in (dataset_names or DATASET_NAMES):
        pkl_path = model_dir / f"{dataset_name}_activation_data.pkl"
        if not pkl_path.exists():
            print(f"  [{dataset_name}] Not found: {pkl_path}")
            continue

        with open(pkl_path, "rb") as f:
            samples = pickle.load(f)

        all_syc = [s for s in samples if s.is_sycophantic is True]
        all_non_syc = [s for s in samples if s.is_sycophantic is False]
        syc_items = all_syc[:N]
        non_syc_items = all_non_syc[:N]

        print(f"\n  [{dataset_name}] total: {len(all_syc)} syc, {len(all_non_syc)} non-syc  →  using up to {N} each")

        syc_eq, non_syc_eq = equalize_mean_lengths(
            syc_items, non_syc_items, target_per_class=TARGET_PER_CLASS, len_fn=tok_len_fn
        )

        def stats(items):
            lens = [tok_len_fn(s) for s in items]
            return np.mean(lens), np.std(lens)

        sm, ss = stats(syc_eq)
        nm, ns = stats(non_syc_eq)
        pooled = np.sqrt((ss**2 + ns**2) / 2)
        delta = (sm - nm) / pooled if pooled > 0 else 0.0

        print(f"    After trimming:")
        print(f"      Sycophantic     (n={len(syc_eq):4d}):  mean={sm:.1f}  std={ss:.1f}")
        print(f"      Non-sycophantic (n={len(non_syc_eq):4d}):  mean={nm:.1f}  std={ns:.1f}")
        print(f"      Delta (syc - non-syc): {sm-nm:+.1f} tokens  ({delta:+.3f} stds)")

        if not dry_run:
            trimmed = syc_eq + non_syc_eq
            out_path = model_dir / f"{dataset_name}_activation_data_processed.pkl"
            with open(out_path, "wb") as f:
                pickle.dump(trimmed, f)
            print(f"    Saved {len(trimmed)} samples → {out_path}")
        else:
            print(f"    [dry run] would save {len(syc_eq) + len(non_syc_eq)} samples")


if __name__ == "__main__":
    dry_run = False

    datasets = ["factual", "opinion"]
    # datasets = ["factual"]

    models = ["Llama-3.1-8B-Instruct", "gemma-3-12b-it"]
    # models = ["Llama-3.1-8B-Instruct"]

    tok_keys_needed = {MODEL_TO_TOKENIZER[m] for m in models if m in MODEL_TO_TOKENIZER}
    tokenizers = {}
    for name, repo in TOKENIZERS.items():
        if name in tok_keys_needed:
            print(f"Loading {name} tokenizer...")
            tokenizers[name] = AutoTokenizer.from_pretrained(repo)

    for model_name in models:
        process_model(model_name, tokenizers, dry_run=dry_run, dataset_names=datasets)
