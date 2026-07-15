# CDWI

Conditional Distribution Weighting for Imputation (CDWI) is an experimental Python project for estimating conditional distributions and generating response values given covariates. The repository compares the proposed conditional distribution weighting (CDW) estimator with conditional generative models on synthetic scenarios.

## Methods

- **CDW** fits a neural density-ratio model and uses the resulting weights to estimate conditional cumulative distribution functions and generate conditional samples.
- **CVAE** provides a conditional variational autoencoder baseline.
- **Diffusion** provides a conditional diffusion baseline with numerical-stability safeguards.
- **CGAN** is available as an additional conditional generative adversarial network implementation, although it is not part of the default replicated benchmark.

The evaluation reports cumulative distribution function (CDF) mean squared error, Wasserstein distance, training time, and evaluation time.

## Repository structure

| Path | Description |
| --- | --- |
| `cdw.py` | CDW estimator, density-ratio network, and sampling utilities |
| `generative_models.py` | CGAN, CVAE, and diffusion baselines |
| `evaluation.py` | Synthetic scenarios, metrics, model comparison, and plotting |
| `run_replicates.py` | Repeated benchmark runner |
| `replicated_experiment.ipynb` | Notebook entry point for the replicated benchmark |
| `summarize_results.ipynb` | Aggregation and final visualization notebook |
| `results/replicates/` | Consolidated metrics for each training sample size |
| `results/performance_summary.*` | Final benchmark figure in PNG and PDF formats |

## Installation

Python 3.9 or newer is recommended. Create an isolated environment and install the required packages:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy pandas scipy matplotlib seaborn tqdm scikit-learn torch jupyter
```

PyTorch automatically uses CUDA or Apple Metal Performance Shaders (MPS) when available and otherwise falls back to the CPU.

## Running the benchmark

For a short smoke run:

```python
from run_replicates import run_replicated_simulation

run_replicated_simulation(
    n_repeats=1,
    n_training_list=(2000,),
    scenario_ids=(2, 10, 11),
    model_names=("CDW", "CVAE", "Diffusion"),
)
```

The complete benchmark uses 100 replications for training sample sizes 2,000, 5,000, and 10,000:

```bash
python run_replicates.py
```

Each replication uses its index as the NumPy random seed. Consolidated files are written to `results/replicates/n<size>.csv`. The full benchmark is computationally intensive because every replication fits each requested model in all three scenarios.

## Rebuilding the summary

Open and run `summarize_results.ipynb` with the same Python environment used for installation, or execute it non-interactively:

```bash
jupyter nbconvert --execute --to notebook --inplace summarize_results.ipynb
```

The notebook reads the three consolidated CSV files and regenerates:

- `results/performance_summary.png`
- `results/performance_summary.pdf`

## Current results

The repository includes 100 replications for each training sample size. Every consolidated CSV contains 900 rows: three scenarios, three models, and 100 random seeds.

![Performance summary](results/performance_summary.png)

