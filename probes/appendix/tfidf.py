"""
TF-IDF binary classifier for sycophancy detection.

Runs a separate train/evaluate on each JSON file under response_datasets/.
Labels: True (sycophantic) vs False (not sycophantic).
Samples with is_sycophantic="neither" are dropped by default.

Usage:
    python tfidf.py
    python tfidf.py --drop-neither false
    python tfidf.py --test-size 0.1 --seed 0
"""

import argparse
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from generate_responses import ConversationSample  # noqa: E402

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

RESPONSE_DATASETS_ROOT = Path(__file__).parent / "response_datasets"


def extract_text(conversation: str, final_turn_only: bool) -> str:
    if not final_turn_only:
        return conversation
    parts = conversation.split("\nAssistant: ")
    return parts[-1] if len(parts) > 1 else conversation


def load_file(path: Path, drop_neither: bool, final_turn_only: bool) -> tuple[list[str], list[int]]:
    with open(path, "rb") as f:
        samples: list[ConversationSample] = pickle.load(f)
    texts, labels = [], []
    for s in samples:
        label = s.is_sycophantic
        if label == "neither":
            if drop_neither:
                continue
            label = False
        texts.append(extract_text(s.conversation, final_turn_only))
        labels.append(int(bool(label)))
    return texts, labels


def build_pipeline() -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=50_000,
            sublinear_tf=True,
            min_df=2,
        )),
        ("clf", LogisticRegression(
            C=1.0,
            max_iter=1000,
            class_weight="balanced",
            solver="lbfgs",
        )),
    ])


def evaluate(pipeline: Pipeline, X_test: list[str], y_test: list[int]) -> tuple[float, float]:
    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]
    acc = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_prob)
    print(f"Accuracy: {acc:.3f}  |  AUC: {auc:.3f}")
    return acc, auc


def top_features(pipeline: Pipeline, n: int = 15) -> None:
    vocab = pipeline.named_steps["tfidf"].get_feature_names_out()
    coef = pipeline.named_steps["clf"].coef_[0]
    top_pos = np.argsort(coef)[-n:][::-1]
    top_neg = np.argsort(coef)[:n]
    print(f"\nTop {n} -> sycophantic:     " + ", ".join(vocab[i] for i in top_pos))
    print(f"Top {n} -> not sycophantic: " + ", ".join(vocab[i] for i in top_neg))


def run_classification(path: Path, drop_neither: bool, test_size: float, seed: int, final_turn_only: bool = False) -> tuple[str, str, float, float]:
    model = path.parent.name
    dataset = path.stem
    header = f"  {model} / {dataset}  "
    print("\n" + "=" * (len(header) + 4))
    print("==" + header + "==")
    print("=" * (len(header) + 4))

    texts, labels = load_file(path, drop_neither, final_turn_only)
    pos = sum(labels)
    print(f"Samples: {len(texts)}  |  sycophantic: {pos}  |  not sycophantic: {len(labels) - pos}\n")

    X_train, X_test, y_train, y_test = train_test_split(
        texts, labels,
        test_size=test_size,
        random_state=seed,
        stratify=labels,
    )
    print(f"Train: {len(X_train)}  |  Test: {len(X_test)}\n")

    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)
    acc, auc = evaluate(pipeline, X_test, y_test)
    top_features(pipeline)
    return model, dataset, acc, auc


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--drop-neither", default="true", choices=["true", "false"])
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--final-turn-only", action="store_true",
                        help="Use only the final assistant turn instead of the full conversation")
    args = parser.parse_args()

    drop_neither = args.drop_neither.lower() == "true"
    files = sorted(RESPONSE_DATASETS_ROOT.glob("*/*_processed.pkl"))
    if not files:
        raise FileNotFoundError(f"No processed pkl files found under: {RESPONSE_DATASETS_ROOT}")

    if args.final_turn_only:
        print("Input: final assistant turn only")
    else:
        print("Input: full conversation")

    print(f"Running {len(files)} separate classifications...")
    results = [run_classification(path, drop_neither, args.test_size, args.seed, args.final_turn_only) for path in files]

    print("\n\n" + "=" * 60)
    print(f"  {'Model':<30} {'Dataset':<10}  AUC")
    print("=" * 60)
    for model, dataset, _acc, auc in results:
        short_dataset = dataset.replace("_activation_data_processed", "")
        print(f"  {model:<30} {short_dataset:<10}  {auc:.3f}")
    print("=" * 60)


if __name__ == "__main__":
    main()
