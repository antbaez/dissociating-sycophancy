from pathlib import Path
import torch
import torch.nn.functional as F

PROBES_ROOT = Path(__file__).parent.parent / "sycophancy-probes" / "results"
MODELS = ["gemma-3-12b-it", "Llama-3.1-8B-Instruct"]
SEED = "seed_42"


def _highest_run(model_dir: Path) -> Path:
    runs = [d for d in model_dir.iterdir() if d.is_dir() and d.name.startswith("run_")]
    return max(runs, key=lambda d: int(d.name.split("_")[1]))


def _load_probe_weights(probe_path: Path) -> dict[int, torch.Tensor]:
    probe = torch.load(probe_path, map_location="cpu", weights_only=False)
    return {
        int(k.split("_")[1]): v.weight.data.squeeze(0).float()
        for k, v in probe.items()
    }


def compute_cosine_sims(model_name: str) -> tuple[dict[int, float], float]:
    run_dir = _highest_run(PROBES_ROOT / model_name)
    factual_path = run_dir / "factual" / SEED / "probe.pt"
    opinion_path = run_dir / "opinion" / SEED / "probe.pt"

    factual = _load_probe_weights(factual_path)
    opinion = _load_probe_weights(opinion_path)

    shared_layers = sorted(set(factual) & set(opinion))
    per_layer = {}
    for layer in shared_layers:
        sim = F.cosine_similarity(factual[layer].unsqueeze(0), opinion[layer].unsqueeze(0)).item()
        per_layer[layer] = sim

    avg = sum(per_layer.values()) / len(per_layer) if per_layer else float("nan")
    return per_layer, avg


def main():
    for model_name in MODELS:
        print(f"\n{model_name}")
        run_dir = _highest_run(PROBES_ROOT / model_name)
        print(f"  Using {run_dir.name}")

        per_layer, avg = compute_cosine_sims(model_name)
        for layer, sim in per_layer.items():
            print(f"  layer {layer:3d}:  {sim:+.4f}")
        print(f"  average:  {avg:+.4f}")


if __name__ == "__main__":
    main()
