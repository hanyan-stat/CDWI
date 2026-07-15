from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import time
import warnings
from evaluation import ComprehensiveSimulation


warnings.filterwarnings("ignore")
RESULTS_DIR = Path("results/replicates")


def create_directories():
    """Create the result directories."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def run_replicated_simulation(
    n_repeats=100,
    n_training_list=(2000, 5000, 10000),
    scenario_ids=(2, 10, 11),
    model_names=("CDW", "CVAE", "Diffusion"),
    p=100,
    verbose=True,
):
    """Run repeated simulations across training sample sizes."""

    create_directories()

    for n_training in n_training_list:
        print(f"\n{'='*80}")
        print(f"Training sample size: {n_training}")
        print(f"{'='*80}")

        results = []

        custom_configs = {
            "Diffusion": {
                "epochs": 500,
                "batch_size": 500,
                "timesteps": 100,
                "hidden_dim": 64,
                "learning_rate": 0.01,
                "n_layers": 2,
                "dropout": 0.1,
                "patience": 15,
                "sampling_steps": 100,
                "verbose": False,
            },
            "CVAE": {
                "epochs": 500,
                "batch_size": 500,
                "latent_dim": 50,
                "hidden_dim": 64,
                "n_layers": 2,
                "dropout": 0.1,
                "beta": 0.8,
                "beta_anneal": True,
                "learning_rate": 0.001,
                "weight_decay": 1e-5,
                "patience": 25,
                "min_epochs": 400,
                "use_residual": False,
                "activation": "leaky_relu",
                "use_batch_norm": True,
                "verbose": False,
            },
            "CDW": {
                "normalize_X": True,
                "batch_size": 600,
                "learning_rate": 0.01,
                "verbose": False,
            },
        }

        for rep in range(1, n_repeats + 1):
            start_time = time.time()

            seed = rep
            np.random.seed(seed)
            print(
                f"\nReplication {rep}/{n_repeats}, seed={seed}, "
                f"training size={n_training}"
            )

            try:

                sim = ComprehensiveSimulation(verbose=False)

                results_df, fig = sim.run_simulation(
                    scenario_ids=scenario_ids,
                    model_names=model_names,
                    model_configs=custom_configs,
                    n_train=n_training,
                    p=p,
                    figsize=(20, 12),
                    save_outputs=False,
                )

                plt.close(fig)

                results_df["repeat_idx"] = rep
                results_df["n_training"] = n_training
                results_df["seed"] = seed

                results.append(results_df)

                elapsed_time = time.time() - start_time
                print(f"Replication {rep} completed in {elapsed_time:.1f} seconds")

                if verbose:

                    for model in model_names:
                        model_data = results_df[results_df["Model"] == model]
                        if not model_data.empty:
                            avg_mse = model_data["MSE"].mean()
                            avg_wass = model_data["Wasserstein"].mean()
                            avg_time = model_data["Training_Time"].mean()
                            print(
                                f"  {model}: MSE={avg_mse:.6f}, "
                                f"Wasserstein={avg_wass:.6f}, "
                                f"training time={avg_time:.2f} seconds"
                            )

            except Exception as e:
                print(f"Replication {rep} failed: {e}")
                import traceback

                traceback.print_exc()

        if results:
            all_results = pd.concat(results, ignore_index=True)

            csv_path = RESULTS_DIR / f"n{n_training}.csv"
            all_results.to_csv(csv_path, index=False)
            print(f"\nSaved replicated results to {csv_path}")

            print("\nAverage performance:")
            for model in model_names:
                model_data = all_results[all_results["Model"] == model]
                if not model_data.empty:
                    avg_mse = model_data["MSE"].mean()
                    avg_wass = model_data["Wasserstein"].mean()
                    avg_time = model_data["Training_Time"].mean()
                    print(
                        f"{model}: MSE={avg_mse:.6f}, "
                        f"Wasserstein={avg_wass:.6f}, "
                        f"training time={avg_time:.2f} seconds"
                    )
        else:
            print("No results were collected.")


if __name__ == "__main__":

    run_replicated_simulation(
        n_repeats=100,
        n_training_list=[2000, 5000, 10000],
        scenario_ids=[2, 10, 11],
        model_names=["CDW", "CVAE", "Diffusion"],
    )
