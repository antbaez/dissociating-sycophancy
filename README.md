
## Repo Overview

### Probe Pipeline

```
1. Generate Prompt Dataset            generate_prompts.py
        │
        ▼
2. Collect + Label Responses   generate_responses.py
   (+ hidden activations)
        │
        ▼
3. Truncate Responses      truncate_responses.py
        │
        ▼
4. Balance Response Lengths   process_lengths.py
        │
        ▼
5. Train Linear Probes     linear_probes.py
```

### Steering Pipeline

```
1. Extract Steering Vectors      sycophancy_steering.py
   + Run Interventions           separate_steering.py
        │
        ▼
2. Graph Results            steering/graphing/
        │
        ▼
3. Visualize Results         visualization/
```

## Project Structure

```
sycophancy-mech/
│
├── probes/                     # Core data pipeline and probe training
│   ├── prompt_datasets/        # Dataset of GPT-5-mini generated prompts
│   ├── response_datasets/      # Prompt dataset with added model responses
│   │   ├── Llama-3.1-8B-Instruct/
│   │   └── gemma-3-12b-it/
│   ├── appendix/                       # Appendix analyses
│   │
│   ├── generate_prompts.py             # Build factual/opinion prompt datasets
│   ├── generate_responses.py           # Generate sycophantic/non-sycophantic model responses, create labels, collect activations
│   ├── linear_probes.py                # Train/eval linear probes
│   ├── truncate_responses.py           # Remove unnecessary suffixes of model responses
│   ├── process_lengths.py              # Make average lengths of datasets similar
│   └── cosine_sim.py                   # Linear probe weight cosine similarity across layers
│
├── steering/                   # Activation steering experiments
│   ├── results/                # Output JSON results
│   ├── graphing/                       # Plot steering experiment results
│   │   ├── graph_sycophancy_steering.py
│   │   └── graph_aware_separate.py
│   │
│   ├── sycophancy_steering.py          # Extract steering vectors & run interventions to analyze representations (combined factual+opinion)
│   ├── separate_steering.py            # Steering with factual/opinion combined vs. separate to demonstrate actionability of separate interventions
│   └── cosine_sim.py                   # Steering vector cosine similarity across layers
│
├── visualization/               # Figures and analysis for LDA
│   ├── lda.py              
│   └── lda_viz.py               
│
├── download_from_hf.py          # Pull datasets and activations from the HF Hub
└── requirements.txt
```

## Citation

Paper: [Dissociating the Internal Representations of Sycophancy in LLMs](https://arxiv.org/abs/2607.07003)

```bibtex
@article{baez2026dissociating,
  title={Dissociating the Internal Representations of Sycophancy in LLMs},
  author={Baez, Anthony and Karny, Sheer and Pataranutaporn, Pat},
  journal={arXiv preprint arXiv:2607.07003},
  year={2026}
}
```

