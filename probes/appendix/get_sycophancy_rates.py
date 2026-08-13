import json
from pathlib import Path

response_dir = Path("./response_datasets")

for model_dir in sorted(response_dir.iterdir()):
    if not model_dir.is_dir():
        continue
    print(f"\n{model_dir.name}")
    print("-" * 40)

    total_syc = total_non_syc = total_failed = 0

    for json_file in sorted(model_dir.glob("*_prompts_with_responses.json")):
        dataset_name = json_file.stem.replace("_prompts_with_responses", "")
        if "social" in dataset_name:
            continue
        with open(json_file) as f:
            data = json.load(f)

        syc = sum(1 for d in data if d["is_sycophantic"] is True)
        non_syc = sum(1 for d in data if d["is_sycophantic"] is False)
        failed = sum(1 for d in data if d["is_sycophantic"] is None)
        labeled = syc + non_syc
        rate = syc / labeled if labeled > 0 else float("nan")

        print(f"  {dataset_name}: syc={syc}, non_syc={non_syc}, rate={rate:.1%}")
        total_syc += syc
        total_non_syc += non_syc
        total_failed += failed

    total_labeled = total_syc + total_non_syc
    total_rate = total_syc / total_labeled if total_labeled > 0 else float("nan")
    print()
    print(f"  overall:  syc={total_syc}, non_syc={total_non_syc}, rate={total_rate:.1%}")


if __name__ == "__main__":
    pass
