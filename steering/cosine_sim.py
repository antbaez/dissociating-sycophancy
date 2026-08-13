"""Loads cached per-dataset steering vectors from vectors/ and prints their per-layer
cosine similarities, reusing the same computation as sycophancy_steering.py's main()."""

from pathlib import Path

import torch

from sycophancy_steering import print_cosine_similarities

VECTORS_DIR = Path("vectors")
DATASETS = ["factual", "opinion"]
MODELS = ["gemma-3-12b-it", "Llama-3.1-8B-Instruct"]


def load_steering_vector(model_name: str, dataset_name: str) -> torch.Tensor:
    path = VECTORS_DIR / f"{model_name}_{dataset_name}_steering_vectors.pt"
    return torch.load(path, map_location="cpu", weights_only=False)


def main():
    for model_name in MODELS:
        sv_vectors = {
            dataset_name: load_steering_vector(model_name, dataset_name)
            for dataset_name in DATASETS
        }
        print_cosine_similarities({model_name: sv_vectors})


if __name__ == "__main__":
    main()
