import os
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from scipy.stats import norm, wasserstein_distance
import time
import concurrent.futures
from functools import lru_cache

from cdw import CDW
from generative_models import CGAN, CVAE, Diffusion


def generate_data(scenario, n=5000, p=5):
    """Generate synthetic data for an evaluation scenario."""
    X = np.random.uniform(-1.2, 1.2, size=(n, p))

    if scenario == 1:

        Y = np.random.uniform(X[:, 0], X[:, 0] + 1, size=n)

    elif scenario == 2:

        mask = X[:, 0] < 0
        Y = np.zeros(n)
        Y[mask] = np.random.normal(1, 0.5, size=np.sum(mask))
        Y[~mask] = np.random.normal(-1, 0.5, size=np.sum(~mask))

    elif scenario == 3:

        std = 0.5 + 0.5 * (X[:, 0] > 0).astype(float)
        Y = np.random.normal(0, std, size=n)

    elif scenario == 4:

        mask = X[:, 0] < 0
        Y = np.zeros(n)
        Y[mask] = np.random.normal(1, 1, size=np.sum(mask))
        Y[~mask] = np.random.exponential(1, size=np.sum(~mask))

    elif scenario == 5:

        mask = X[:, 0] > 0
        Y = np.zeros(n)
        Y[mask] = np.random.uniform(0, X[mask, 0], size=np.sum(mask))
        Y[~mask] = np.random.uniform(X[~mask, 0], 0, size=np.sum(~mask))

    elif scenario == 6:

        mask = X[:, 0] > 0
        Y = np.zeros(n)

        Y[~mask] = np.random.uniform(-1, 1, size=np.sum(~mask))

        Y[mask] = np.random.uniform(-2, 2, size=np.sum(mask))

    elif scenario == 7:

        mean = X[:, 0] ** 2
        std = 0.5
        Y = np.random.normal(mean, std, size=n)

    elif scenario == 8:

        mean = np.exp(X[:, 0])
        std = 0.5
        Y = np.random.normal(mean, std, size=n)

    elif scenario == 9:

        mean = np.exp(X[:, 0])
        std = np.maximum(0.1, 0.5 * np.abs(X[:, 0]))
        Y = np.random.normal(mean, std, size=n)

    elif scenario == 10:

        mean = 0
        std = np.maximum(X[:, 0] + 1.5, 0.05)
        Y = np.random.normal(mean, std, size=n)

    elif scenario == 11:

        mask = X[:, 0] <= 0
        Y = np.zeros(n)

        Y[mask] = np.random.normal(0, np.sqrt(3), size=np.sum(mask))

        Y[~mask] = np.random.uniform(-np.sqrt(3), np.sqrt(3), size=np.sum(~mask))

    return X, Y


def get_true_cdf(scenario_id, x, y):
    """Evaluate the true conditional cumulative distribution function."""
    if scenario_id == 1:

        if y <= x[0]:
            return 0
        elif y >= x[0] + 1:
            return 1
        else:
            return y - x[0]

    elif scenario_id == 2:

        if x[0] < 0:
            return norm.cdf(y, loc=1, scale=0.5)
        else:
            return norm.cdf(y, loc=-1, scale=0.5)

    elif scenario_id == 3:

        std = 0.5 + 0.5 * (x[0] > 0)
        return norm.cdf(y, loc=0, scale=std)

    elif scenario_id == 4:

        if x[0] < 0:
            return norm.cdf(y, loc=1, scale=1)
        else:
            return 1 - np.exp(-y) if y >= 0 else 0

    elif scenario_id == 5:

        if x[0] > 0:
            if y <= 0:
                return 0
            elif y >= x[0]:
                return 1
            else:
                return y / x[0]
        else:
            if y <= x[0]:
                return 0
            elif y >= 0:
                return 1
            else:
                return (y - x[0]) / (-x[0])

    elif scenario_id == 6:

        if x[0] <= 0:

            if y <= -1:
                return 0
            elif y >= 1:
                return 1
            else:
                return (y + 1) / 2
        else:

            if y <= -2:
                return 0
            elif y >= 2:
                return 1
            else:
                return (y + 2) / 4

    elif scenario_id == 7:

        mean = x[0] ** 2
        std = 0.5
        return norm.cdf(y, loc=mean, scale=std)

    elif scenario_id == 8:

        mean = np.exp(x[0])
        std = 0.5
        return norm.cdf(y, loc=mean, scale=std)

    elif scenario_id == 9:

        mean = np.exp(x[0])
        std = max(0.1, 0.5 * abs(x[0]))
        return norm.cdf(y, loc=mean, scale=std)

    elif scenario_id == 10:

        mean = 0
        std = max(x[0] + 1.2, 0.02)
        return norm.cdf(y, loc=mean, scale=std)

    elif scenario_id == 11:

        if x[0] <= 0:

            return norm.cdf(y, loc=0, scale=np.sqrt(3))
        else:

            if y <= -np.sqrt(3):
                return 0
            elif y >= np.sqrt(3):
                return 1
            else:
                return (y + np.sqrt(3)) / (2 * np.sqrt(3))


def evaluate_single_model(name, model, x_test_points, y_test_values, scenario_id):
    """Evaluate one fitted model on a test grid."""
    start_time = time.time()
    print(f"开始评估模型: {name}")

    @lru_cache(maxsize=1000)
    def cached_true_cdf(scenario, x_tuple, y):
        return get_true_cdf(scenario, np.array(x_tuple), y)

    mse_total = 0
    wasserstein_total = 0

    for x in x_test_points:

        x_tuple = tuple(x)

        true_cdfs = np.array(
            [cached_true_cdf(scenario_id, x_tuple, y) for y in y_test_values]
        )

        try:

            est_cdfs = model(x, y_test_values)

            mse_total += np.sum((est_cdfs - true_cdfs) ** 2)

            wasserstein_total += wasserstein_distance(true_cdfs, est_cdfs)

        except Exception as e:
            print(f"模型 {name} 在评估点 x={x} 时出错: {e}")

            mse_total += len(y_test_values)
            wasserstein_total += 1.0

    mse = mse_total / (len(x_test_points) * len(y_test_values))
    wasserstein = wasserstein_total / len(x_test_points)

    print(f"Model {name} evaluation done. Time: {time.time() - start_time:.2f} seconds")
    return {"MSE": mse, "Wasserstein": wasserstein}


def evaluate_models_optimized(models, x_test_points, y_test_values, scenario_id):
    """Evaluate fitted models concurrently."""
    results = {}

    with concurrent.futures.ThreadPoolExecutor(
        max_workers=min(len(models), 4)
    ) as executor:
        future_to_model = {
            executor.submit(
                evaluate_single_model,
                name,
                model,
                x_test_points,
                y_test_values,
                scenario_id,
            ): name
            for name, model in models.items()
        }

        for future in concurrent.futures.as_completed(future_to_model):
            model_name = future_to_model[future]
            try:
                results[model_name] = future.result()
            except Exception as e:
                print(f"评估模型 {model_name} 时出错: {e}")
                results[model_name] = {"MSE": float("inf"), "Wasserstein": float("inf")}

    return pd.DataFrame.from_dict(results, orient="index")


def plot_cdf_comparison(
    methods_dict,
    scenario_id,
    x_test_points=None,
    y_range=None,
    figsize=(15, 10),
    n_cols=3,
):
    """Plot estimated and true conditional distributions."""
    if y_range is None:
        y_range = [-5, 5]

    if x_test_points is None:

        single_mode = True
        figsize = (8, 6)
    else:

        single_mode = False
        n_points = len(x_test_points)
        n_rows = (n_points + n_cols - 1) // n_cols

    y_values = np.linspace(y_range[0], y_range[1], 200)

    @lru_cache(maxsize=1000)
    def cached_true_cdf(scenario, x_tuple, y):
        return get_true_cdf(scenario, np.array(x_tuple), y)

    method_colors = {
        "CDW": "#E41A1C",
        "CGAN": "#377EB8",
        "Engression": "#4DAF4A",
        "CVAE": "#984EA3",
        "Diffusion": "#FF7F00",
    }

    line_styles = ["-", "--", "-.", ":", "-"]
    line_widths = [2.0, 2.0, 2.0, 2.0, 2.0]

    if single_mode:
        fig, ax = plt.subplots(1, 1, figsize=figsize)
        axes = [ax]
    else:
        fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
        axes = axes.flatten()

        for i in range(n_points, len(axes)):
            axes[i].set_visible(False)

    points_to_plot = [x_test_points] if single_mode else x_test_points

    legend_elements = []

    true_cdf_values = {}

    for i, x in enumerate(points_to_plot):
        x_tuple = tuple(x) if not np.isscalar(x) else (x,)
        true_values = np.array(
            [cached_true_cdf(scenario_id, x_tuple, y) for y in y_values]
        )
        true_cdf_values[x_tuple] = true_values

    model_cdf_values = {}
    for name, estimator in methods_dict.items():
        model_cdf_values[name] = {}
        for i, x in enumerate(points_to_plot):

            if hasattr(estimator, "__call__"):
                try:

                    est_values = estimator(x, y_values)
                except:

                    est_values = np.array([estimator(x, y) for y in y_values])
                model_cdf_values[name][
                    tuple(x) if not np.isscalar(x) else (x,)
                ] = est_values

    for i, x in enumerate(points_to_plot):
        if i >= len(axes):
            break

        ax = axes[i]
        x_tuple = tuple(x) if not np.isscalar(x) else (x,)

        true_values = true_cdf_values[x_tuple]
        (line,) = ax.plot(
            y_values, true_values, color="black", linewidth=2.5, label="True"
        )

        if i == 0:
            legend_elements.append(line)

        for j, (name, _) in enumerate(methods_dict.items()):
            if name not in model_cdf_values:
                continue

            est_values = model_cdf_values[name][x_tuple]
            color = method_colors.get(name, f"C{j}")
            line_style = line_styles[j % len(line_styles)]
            line_width = line_widths[j % len(line_widths)]

            (line,) = ax.plot(
                y_values,
                est_values,
                linestyle=line_style,
                color=color,
                linewidth=line_width,
                label=name,
            )

            if i == 0:
                legend_elements.append(line)

        ax.set_title(f"x1 = {x[0]:.2f}", fontsize=12)
        ax.set_xlabel("y", fontsize=10)
        ax.set_ylabel("F(y|x)", fontsize=10)
        ax.grid(True, alpha=0.3, linestyle="--")
        ax.set_xlim(y_range)
        ax.set_ylim(-0.05, 1.05)

    scenario_titles = {
        1: "scenario 1: Y ~ Uniform(X1, X1+1)",
        2: "scenario 2: Y ~ Normal(0.5·I(X1>0), 1)",
        3: "scenario 3: Y ~ Normal(0, 0.5+0.5·I(X1>0))",
        4: "scenario 4: Y ~ I(X1<0)·Normal(-1,1) + I(X1>0)·Exp(1)",
        5: "scenario 5: Y ~ Uniform(0, |X1|)",
        6: "Scenario 6: Y ~ Uniform(-1,1) if X1≤0; Uniform(-2,2) if X1>0",
        7: "Scenario 7: Y ~ N(X1^2, 0.5)",
        8: "Scenario 8: Y ~ N(exp(X1), 0.3)",
        9: "Scenario 9: Y ~ N(0, max(0.1, 0.5·|X1|))",
        10: "Scenario 10: Y ~ N(0, X1 + 1.2)",
    }

    if not single_mode:
        labels = ["True CDF"] + [name for name in methods_dict.keys()]
        fig.legend(
            legend_elements,
            labels,
            loc="lower center",
            ncol=len(methods_dict) + 1,
            bbox_to_anchor=(0.5, 0.02),
            fontsize=10,
            frameon=True,
        )
        fig.suptitle(
            scenario_titles.get(scenario_id, f"scenario {scenario_id}"), fontsize=14
        )
        plt.subplots_adjust(bottom=0.12, wspace=0.3, hspace=0.4)
    else:
        ax.legend(loc="best", fontsize=10)
        ax.set_title(
            f"{scenario_titles.get(scenario_id, f'scenario {scenario_id}')} - x1 = {x_test_points[0]:.2f}",
            fontsize=12,
        )

    plt.tight_layout()

    if not single_mode:
        plt.subplots_adjust(bottom=0.12)

    return fig


def generate_true_samples(scenario_id, x_values, p, samples_per_x=100):
    """Generate real conditional distribution samples"""
    all_x = []
    all_y = []

    for x_val in x_values:

        x = np.zeros(p)
        x[0] = x_val

        if scenario_id == 1:

            y_samples = np.random.uniform(x_val, x_val + 1, samples_per_x)

        elif scenario_id == 2:

            if x_val < 0:
                y_samples = np.random.normal(1, 0.5, samples_per_x)
            else:
                y_samples = np.random.normal(-1, 0.5, samples_per_x)

        elif scenario_id == 3:

            std = 0.5 + 0.5 * (x_val > 0)
            y_samples = np.random.normal(0, std, samples_per_x)

        elif scenario_id == 4:

            if x_val < 0:
                y_samples = np.random.normal(1, 1, samples_per_x)
            else:
                y_samples = np.random.exponential(1, samples_per_x)

        elif scenario_id == 5:

            if x_val > 0:
                y_samples = np.random.uniform(0, x_val, samples_per_x)
            else:
                y_samples = np.random.uniform(x_val, 0, samples_per_x)

        elif scenario_id == 6:

            if x_val <= 0:

                y_samples = np.random.uniform(-1, 1, samples_per_x)
            else:

                y_samples = np.random.uniform(-2, 2, samples_per_x)

        elif scenario_id == 7:

            mean = x_val**2
            std = 0.5
            y_samples = np.random.normal(mean, std, samples_per_x)

        elif scenario_id == 8:

            mean = np.exp(x_val)
            std = 0.5
            y_samples = np.random.normal(mean, std, samples_per_x)

        elif scenario_id == 9:

            mean = np.exp(x_val)
            std = max(0.1, 0.5 * abs(x_val))
            y_samples = np.random.normal(mean, std, samples_per_x)

        elif scenario_id == 10:

            mean = 0
            std = max(x_val + 1.2, 0.05)
            y_samples = np.random.normal(mean, std, samples_per_x)

        elif scenario_id == 11:

            if x_val <= 0:

                y_samples = np.random.normal(0, np.sqrt(3), samples_per_x)
            else:

                sqrt_3 = np.sqrt(3)
                y_samples = np.random.uniform(-sqrt_3, sqrt_3, samples_per_x)

        all_x.extend([x_val] * samples_per_x)
        all_y.extend(y_samples)

        all_x.extend([x_val] * samples_per_x)
        all_y.extend(y_samples)

    return np.array(all_x), np.array(all_y)


def generate_model_samples(
    model_instance,
    x_values,
    p,
    samples_per_x=100,
    model_type="CDW",
    CDW_method="importance",
    CDW_extrapolate=0,
):
    """Generate samples from given model"""
    all_x = []
    all_y = []

    for x_val in x_values:

        x = np.zeros(p)
        x[0] = x_val

        try:

            if model_type == "CDW":
                y_samples = model_instance.generate(
                    x=x,
                    size=samples_per_x,
                    method=CDW_method,
                    extrapolate=CDW_extrapolate,
                )
            elif model_type == "CGAN":
                y_samples = model_instance.generate(x=x, size=samples_per_x)
            elif model_type == "Engression":
                y_samples = model_instance.generate(x=x, size=samples_per_x).flatten()
            elif model_type == "CVAE":
                y_samples = model_instance.generate(x=x, size=samples_per_x)
            elif model_type == "Diffusion":
                y_samples = model_instance.generate(x=x, size=samples_per_x)
            else:
                raise ValueError(f"Unknown model type: {model_type}")

            if y_samples is None or len(y_samples) == 0:
                print(f"Warning: {model_type} returned empty sample at x={x_val}")
                continue

            y_samples = np.array(y_samples)
            valid_mask = ~np.isnan(y_samples)
            y_samples = y_samples[valid_mask]

            if len(y_samples) == 0:
                print(f"Warning: All samples from {model_type} at x={x_val} are NaN")
                continue

            all_x.extend([x_val] * len(y_samples))
            all_y.extend(y_samples.tolist())

        except Exception as e:
            print(f"Error generating {model_type} samples at x={x_val}: {str(e)}")

    return np.array(all_x), np.array(all_y)


def plot_samples_and_regression(x_values, samples_dict, scenario_id):
    """Plot scatter points and regression functions"""
    fig, axes = plt.subplots(3, 2, figsize=(18, 21))
    axes = axes.flatten()

    x_smooth = np.linspace(min(x_values), max(x_values), 100)

    if scenario_id == 1:

        true_mean = x_smooth + 0.5
        q05 = x_smooth + 0.05
        q95 = x_smooth + 0.95
        ylim = (-2, 3)

    elif scenario_id == 2:

        true_mean = np.where(x_smooth < 0, 1, -1)
        std = 0.5
        q05 = true_mean - 1.645 * std
        q95 = true_mean + 1.645 * std
        ylim = (-3, 3)

    elif scenario_id == 3:

        true_mean = np.zeros_like(x_smooth)
        std = 0.5 + 0.5 * (x_smooth > 0).astype(float)
        q05 = -1.645 * std
        q95 = 1.645 * std
        ylim = (-3, 3)

    elif scenario_id == 4:

        true_mean = 1 * (x_smooth < 0).astype(float) + (x_smooth > 0).astype(float)

        q05 = np.zeros_like(x_smooth)
        q95 = np.zeros_like(x_smooth)

        mask_neg = x_smooth < 0
        q05[mask_neg] = 1 - 1.645
        q95[mask_neg] = 1 + 1.645

        mask_pos = ~mask_neg
        q05[mask_pos] = -np.log(1 - 0.05)
        q95[mask_pos] = -np.log(1 - 0.95)
        ylim = (-2, 5)

    elif scenario_id == 5:

        true_mean = np.zeros_like(x_smooth)
        q05 = np.zeros_like(x_smooth)
        q95 = np.zeros_like(x_smooth)

        pos_mask = x_smooth > 0
        true_mean[pos_mask] = x_smooth[pos_mask] / 2
        q05[pos_mask] = x_smooth[pos_mask] * 0.05
        q95[pos_mask] = x_smooth[pos_mask] * 0.95

        neg_mask = ~pos_mask
        true_mean[neg_mask] = x_smooth[neg_mask] / 2
        q05[neg_mask] = x_smooth[neg_mask] * 0.95
        q95[neg_mask] = x_smooth[neg_mask] * 0.05

        max_abs_x = max(np.abs(min(x_values)), np.abs(max(x_values)))
        ylim = (-max_abs_x * 1.1, max_abs_x * 1.1)

    elif scenario_id == 6:

        true_mean = np.zeros_like(x_smooth)
        q05 = np.zeros_like(x_smooth)
        q95 = np.zeros_like(x_smooth)

        for i, x in enumerate(x_smooth):
            if x <= 0:

                q05[i] = -1 + 0.1
                q95[i] = 1 - 0.1
            else:

                q05[i] = -2 + 0.2
                q95[i] = 2 - 0.2

        ylim = (-3, 3)

    elif scenario_id == 7:

        true_mean = x_smooth**2
        std = 0.5

        q05 = true_mean - 1.96 * std
        q95 = true_mean + 1.96 * std

        max_x_squared = max(x_smooth) ** 2
        ylim = (-0.5, max_x_squared + 2 * std)

    elif scenario_id == 8:

        true_mean = np.exp(x_smooth)
        std = 0.5

        q05 = true_mean - 1.96 * std
        q95 = true_mean + 1.96 * std

        max_exp_value = np.exp(max(x_smooth))
        ylim = (-1, max_exp_value + 4 * std)

    elif scenario_id == 9:

        true_mean = np.exp(x_smooth)
        std = np.maximum(0.1, 0.5 * np.abs(x_smooth))

        q05 = true_mean - 1.96 * std
        q95 = true_mean + 1.96 * std

        max_std = 0.5 * max(abs(min(x_smooth)), abs(max(x_smooth)))
        max_std = max(max_std, 0.1)
        max_exp_value = np.exp(max(x_smooth))

        ylim = (-1, max_exp_value + 4 * std)

    elif scenario_id == 10:

        true_mean = np.zeros_like(x_smooth)
        std = np.maximum(x_smooth + 2, 0.05)

        q05 = true_mean - 1.96 * std
        q95 = true_mean + 1.96 * std

        max_std = max(x_smooth) + 1.05
        ylim = (-3 * max_std, 3 * max_std)

    elif scenario_id == 11:

        true_mean = np.zeros_like(x_smooth)
        q05 = np.zeros_like(x_smooth)
        q95 = np.zeros_like(x_smooth)

        sqrt_3 = np.sqrt(3)

        mask_neg = x_smooth <= 0
        q05[mask_neg] = -1.645 * sqrt_3
        q95[mask_neg] = 1.645 * sqrt_3

        mask_pos = x_smooth > 0
        q05[mask_pos] = -sqrt_3 + 0.05 * (2 * sqrt_3)
        q95[mask_pos] = sqrt_3 - 0.05 * (2 * sqrt_3)

        ylim = (-5, 5)

    colors = {
        "True": "black",
        "CDW": "blue",
        "CGAN": "red",
        "Engression": "green",
        "CVAE": "purple",
        "Diffusion": "orange",
    }
    title_mapping = {
        "True": "True Data",
        "CDW": "CDW Generation",
        "CGAN": "CGAN Generation",
        "Engression": "Engression Generation",
        "CVAE": "CVAE Generation",
        "Diffusion": "Diffusion Generation",
    }

    for name, (x, y) in samples_dict.items():
        print(f"{name} sample shape: x={x.shape}, y={y.shape}")

    for i, (name, (x, y)) in enumerate(samples_dict.items()):
        ax = axes[i]

        if len(x) != len(y):
            print(f"Warning: {name} x and y lengths mismatch! x:{len(x)}, y:{len(y)}")

            min_len = min(len(x), len(y))
            x = x[:min_len]
            y = y[:min_len]

        ax.scatter(x, y, alpha=0.3, s=20, label=f"{name} samples", color=colors[name])

        x_unique = np.sort(np.unique(x))
        y_means = []
        y_stds = []
        y_q05 = []
        y_q95 = []

        for x_val in x_unique:
            y_at_x = y[x == x_val]
            if len(y_at_x) > 0:
                y_means.append(np.mean(y_at_x))
                y_stds.append(np.std(y_at_x))

                y_q05.append(np.percentile(y_at_x, 5))
                q95_val = np.percentile(y_at_x, 95)
                y_q95.append(q95_val)

        if len(x_unique) > 0:
            ax.plot(
                x_unique,
                y_means,
                "-o",
                linewidth=2,
                markersize=4,
                color=colors[name],
                label=f"{name} mean",
            )

            if name != "True":
                ax.fill_between(
                    x_unique,
                    y_q05,
                    y_q95,
                    color=colors[name],
                    alpha=0.2,
                    label="90% prediction interval",
                )

        if name == "True":

            ax.plot(x_smooth, true_mean, "k--", linewidth=2, label="True mean function")

            ax.fill_between(
                x_smooth, q05, q95, color="gray", alpha=0.2, label="True 90% interval"
            )

        ax.set_title(title_mapping[name], fontsize=14)
        ax.set_xlabel("X1", fontsize=12)
        ax.set_ylabel("Y", fontsize=12)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=10)

        ax.set_ylim(ylim)

    scenario_titles = {
        1: "Scenario 1: Y ~ Uniform(X1, X1+1)",
        2: "Scenario 2: Y ~ Normal(0.5·I(X1>0), 1)",
        3: "Scenario 3: Y ~ Normal(0, 0.5+0.5·I(X1>0))",
        4: "Scenario 4: Y ~ I(X1<0)·Normal(-1,1) + I(X1≥0)·Exp(1)",
        5: "Scenario 5: Y ~ Uniform(0, |X1|)",
        6: "Scenario 6: Y ~ Uniform(-1,1) if X1≤0; Uniform(-4,4) if X1>0",
        7: "Scenario 7: Y ~ N(X1^2, 0.5)",
        9: "Scenario 9: Y ~ N(0, max(0.1, 0.5·|X1|))",
        10: "Scenario 10: Y ~ N(0, X1 + 1.2)",
    }

    fig.suptitle(
        scenario_titles.get(scenario_id, f"Scenario {scenario_id}"),
        fontsize=18,
        y=0.995,
    )

    plt.tight_layout()
    plt.subplots_adjust(top=0.95)
    plt.show()


class ComprehensiveSimulation:
    """Run model training, evaluation, and visualization."""

    def __init__(self, verbose=True):
        self.verbose = verbose
        self.results = {}
        self.trained_models = {}
        self.sample_data = {}

    def run_simulation(
        self,
        scenario_ids,
        model_names,
        n_train=5000,
        n_test=1000,
        p=50,
        x_test_range=(-1, 1),
        n_test_points=100,
        samples_per_x=50,
        y_range=(-4, 4),
        figsize=None,
        model_configs=None,
        results_filename="simulation_results",
        fig_filename="simulation_visualization",
        save_outputs=True,
    ):
        """Run the requested simulation scenarios."""
        if len(scenario_ids) != 3:
            raise ValueError("必须提供3个场景ID")

        num_models = len(model_names)
        num_cols = num_models + 1

        if figsize is None:
            figsize = (max(16, 4 * num_cols), 12)

        if model_configs is None:
            model_configs = {
                "CDW": {"normalize_X": True, "max_pairs": 100000, "batch_size": 500},
                "CGAN": {"epochs": 300, "batch_size": 500},
                "Engression": {"num_epochs": 300, "batch_size": 500},
                "Diffusion": {"timesteps": 50, "epochs": 300},
                "CVAE": {"epochs": 300, "batch_size": 500},
            }

        if self.verbose:
            print("=" * 60)
            print("Start evaluation")
            print(f"场景: {scenario_ids}")
            print(f"模型: {model_names}")
            print(f"训练样本: {n_train}, 测试样本: {n_test}, 维度: {p}")
            print("=" * 60)

        self._generate_data_and_train_models(
            scenario_ids, model_names, n_train, p, model_configs
        )

        results_df = self._evaluate_models(
            scenario_ids, model_names, x_test_range, n_test_points, y_range, p
        )

        x_values = np.linspace(x_test_range[0], x_test_range[1], n_test_points)
        self._generate_samples_for_visualization(
            scenario_ids, model_names, x_values, p, samples_per_x
        )

        fig = self._create_visualization(scenario_ids, model_names, figsize)

        if save_outputs:
            self._save_results(results_df, fig, results_filename, fig_filename)

        return results_df, fig

    def _generate_data_and_train_models(
        self, scenario_ids, model_names, n_train, p, model_configs
    ):
        """Generate data and fit the requested models."""

        for scenario_id in scenario_ids:
            if self.verbose:
                print(f"\n--- 处理场景 {scenario_id} ---")

            if self.verbose:
                print(f"生成场景 {scenario_id} 的训练数据...")
            X_train, Y_train = generate_data(scenario_id, n=n_train, p=p)

            if scenario_id not in self.trained_models:
                self.trained_models[scenario_id] = {}

            for model_name in model_names:
                if self.verbose:
                    print(f"  训练模型: {model_name}")

                try:
                    model_config = model_configs.get(model_name, {})

                    if model_name == "CDW":

                        model = CDW(X_train, Y_train, **model_config)
                        training_time = model.nn_training_time

                    elif model_name == "CGAN":

                        start_time = time.time()
                        model = CGAN(X_train, Y_train, **model_config)
                        training_time = time.time() - start_time

                    elif model_name == "Diffusion":
                        start_time = time.time()
                        model = Diffusion(X_train, Y_train, **model_config)
                        training_time = time.time() - start_time

                    elif model_name == "CVAE":
                        start_time = time.time()
                        model = CVAE(X_train, Y_train, **model_config)
                        training_time = time.time() - start_time

                    else:
                        raise ValueError(f"未知的模型类型: {model_name}")

                    self.trained_models[scenario_id][model_name] = {
                        "model": model,
                        "training_time": training_time,
                    }

                    if self.verbose:
                        print(f"    完成! 记录的训练时间: {training_time:.2f}秒")

                except Exception as e:
                    print(f"    错误: {str(e)}")
                    import traceback

                    traceback.print_exc()
                    self.trained_models[scenario_id][model_name] = {
                        "model": None,
                        "training_time": float("inf"),
                        "error": str(e),
                    }

    def _evaluate_models(
        self, scenario_ids, model_names, x_test_range, n_test_points, y_range, p
    ):
        """Evaluate the fitted models."""

        x_test_points = []
        for _ in range(n_test_points):
            x = np.zeros(p)
            x[0] = np.random.uniform(x_test_range[0], x_test_range[1])
            x_test_points.append(x)

        y_test_values = np.linspace(y_range[0], y_range[1], 100)

        results = []

        for scenario_id in scenario_ids:

            for model_name in model_names:

                if (
                    scenario_id in self.trained_models
                    and model_name in self.trained_models[scenario_id]
                    and self.trained_models[scenario_id][model_name]["model"]
                    is not None
                ):

                    model_info = self.trained_models[scenario_id][model_name]
                    model = model_info["model"]
                    training_time = model_info["training_time"]

                    start_time = time.time()
                    mse, wasserstein = self._calculate_metrics(
                        model, x_test_points, y_test_values, scenario_id
                    )
                    evaluation_time = time.time() - start_time

                    results.append(
                        {
                            "Scenario": scenario_id,
                            "Model": model_name,
                            "MSE": mse,
                            "Wasserstein": wasserstein,
                            "Training_Time": training_time,
                            "Evaluation_Time": evaluation_time,
                        }
                    )

                else:

                    results.append(
                        {
                            "Scenario": scenario_id,
                            "Model": model_name,
                            "MSE": float("inf"),
                            "Wasserstein": float("inf"),
                            "Training_Time": float("inf"),
                            "Evaluation_Time": float("inf"),
                        }
                    )
                    print(f"      模型不可用")

        return pd.DataFrame(results)

    def _calculate_metrics(self, model, x_test_points, y_test_values, scenario_id):
        """Compute distributional error metrics."""

        mse_total = 0
        wasserstein_total = 0
        valid_evaluations = 0

        test_subset = x_test_points[::2] if len(x_test_points) > 10 else x_test_points

        for x_test in test_subset:
            try:

                true_cdfs = np.array(
                    [get_true_cdf(scenario_id, x_test, y) for y in y_test_values]
                )

                if hasattr(model, "cdf"):
                    est_cdfs = model.cdf(x_test, y_test_values)
                    if not hasattr(est_cdfs, "__len__"):
                        est_cdfs = np.array(
                            [model.cdf(x_test, y) for y in y_test_values]
                        )
                else:

                    continue

                est_cdfs = np.asarray(est_cdfs)
                if est_cdfs.shape != true_cdfs.shape:
                    est_cdfs = est_cdfs.flatten()
                    if len(est_cdfs) != len(true_cdfs):
                        continue

                mse_total += np.mean((est_cdfs - true_cdfs) ** 2)
                wasserstein_total += wasserstein_distance(true_cdfs, est_cdfs)
                valid_evaluations += 1

            except Exception as e:
                if self.verbose:
                    print(f"        警告: 评估测试点时出错: {str(e)}")
                continue

        if valid_evaluations > 0:
            mse = mse_total / valid_evaluations
            wasserstein = wasserstein_total / valid_evaluations
        else:
            mse = float("inf")
            wasserstein = float("inf")

        return mse, wasserstein

    def _generate_samples_for_visualization(
        self, scenario_ids, model_names, x_values, p, samples_per_x
    ):
        """Generate samples for the comparison figure."""

        for scenario_id in scenario_ids:

            self.sample_data[scenario_id] = {}

            true_x, true_y = generate_true_samples(
                scenario_id, x_values, p, samples_per_x
            )
            self.sample_data[scenario_id]["True"] = (true_x, true_y)

            for model_name in model_names:
                if (
                    scenario_id in self.trained_models
                    and model_name in self.trained_models[scenario_id]
                    and self.trained_models[scenario_id][model_name]["model"]
                    is not None
                ):

                    model = self.trained_models[scenario_id][model_name]["model"]

                    try:
                        model_x, model_y = generate_model_samples(
                            model, x_values, p, samples_per_x, model_name
                        )
                        self.sample_data[scenario_id][model_name] = (model_x, model_y)

                    except Exception as e:
                        print(f"    {model_name}: 样本生成失败 - {str(e)}")
                        self.sample_data[scenario_id][model_name] = (
                            np.array([]),
                            np.array([]),
                        )
                else:
                    self.sample_data[scenario_id][model_name] = (
                        np.array([]),
                        np.array([]),
                    )
                    print(f"    {model_name}: 模型不可用")

    def _create_visualization(self, scenario_ids, model_names, figsize):
        """Create the simulation comparison figure."""

        if self.verbose:
            print(f"\n--- 创建可视化图形 ---")

        num_models = len(model_names)
        num_cols = num_models + 1
        fig, axes = plt.subplots(3, num_cols, figsize=figsize)

        if num_cols == 1:
            axes = axes.reshape(3, 1)
        elif len(axes.shape) == 1:
            axes = axes.reshape(3, num_cols)

        colors = {
            "True": "#2E2E2E",
            "CDW": "#E74C3C",
            "CGAN": "#3498DB",
            "Engression": "#2ECC71",
            "Diffusion": "#F39C12",
            "CVAE": "#9B59B6",
        }

        y_ranges = {
            1: (-1, 3),
            2: (-3, 4),
            3: (-3, 3),
            4: (-3, 5),
            5: (-2, 2),
            6: (-3, 3),
            7: (-1, 3),
            8: (-1, 4),
            9: (-1, 8),
            10: (-4, 4),
            11: (-5, 5),
        }

        axes[0, 0].set_title(
            "True Data", fontsize=14, fontweight="bold", pad=15, color="black"
        )

        for j, model_name in enumerate(model_names):
            axes[0, j + 1].set_title(model_name, fontsize=14, fontweight="bold", pad=15)

        for i, scenario_id in enumerate(scenario_ids):

            scenario_label = ["Scenario A", "Scenario B", "Scenario C"][i]

            ax = axes[i, 0]
            if (
                scenario_id in self.sample_data
                and "True" in self.sample_data[scenario_id]
            ):

                true_x, true_y = self.sample_data[scenario_id]["True"]

                if len(true_x) > 0 and len(true_y) > 0:

                    valid_mask = np.isfinite(true_x) & np.isfinite(true_y)
                    clean_x = true_x[valid_mask]
                    clean_y = true_y[valid_mask]

                    if len(clean_x) > 0:

                        if len(clean_x) > 1000:
                            indices = np.random.choice(
                                len(clean_x), 1000, replace=False
                            )
                            plot_x = clean_x[indices]
                            plot_y = clean_y[indices]
                        else:
                            plot_x = clean_x
                            plot_y = clean_y

                        ax.scatter(
                            plot_x,
                            plot_y,
                            alpha=0.6,
                            s=15,
                            color="black",
                            edgecolors="none",
                        )
                    else:
                        self._add_no_data_text(ax, "No valid samples")
                else:
                    self._add_no_data_text(ax, "No samples")
            else:
                self._add_no_data_text(ax, "True data unavailable")

            ax.grid(True, alpha=0.25, linestyle="--")
            ax.set_xlabel("X1", fontsize=12)
            ax.set_ylabel("Y", fontsize=12, fontweight="bold")

            if scenario_id in y_ranges:
                ax.set_ylim(y_ranges[scenario_id])

            for j, model_name in enumerate(model_names):
                ax = axes[i, j + 1]

                if (
                    scenario_id in self.sample_data
                    and model_name in self.sample_data[scenario_id]
                ):

                    model_x, model_y = self.sample_data[scenario_id][model_name]

                    if len(model_x) > 0 and len(model_y) > 0:

                        valid_mask = np.isfinite(model_x) & np.isfinite(model_y)
                        clean_x = model_x[valid_mask]
                        clean_y = model_y[valid_mask]

                        if len(clean_x) > 0:

                            if len(clean_x) > 1000:
                                indices = np.random.choice(
                                    len(clean_x), 1000, replace=False
                                )
                                plot_x = clean_x[indices]
                                plot_y = clean_y[indices]
                            else:
                                plot_x = clean_x
                                plot_y = clean_y

                            color = colors.get(model_name, f"C{j}")
                            ax.scatter(
                                plot_x,
                                plot_y,
                                alpha=0.6,
                                s=15,
                                color=color,
                                edgecolors="none",
                            )
                        else:
                            self._add_no_data_text(ax, "No valid samples")
                    else:
                        self._add_no_data_text(ax, "No samples")
                else:
                    self._add_no_data_text(ax, "Model unavailable")

                ax.grid(True, alpha=0.3, linestyle="--")
                ax.set_xlabel("X1", fontsize=12)

                if j == num_models - 1:

                    ax2 = ax.twinx()
                    ax2.set_ylabel(
                        scenario_label,
                        fontsize=12,
                        fontweight="bold",
                        rotation=270,
                        labelpad=20,
                    )
                    ax2.set_yticks([])

                if scenario_id in y_ranges:
                    ax.set_ylim(y_ranges[scenario_id])

        plt.tight_layout(pad=2.0)

        plt.subplots_adjust(top=0.94)

        return fig

    def _add_no_data_text(self, ax, text):
        """Mark a panel whose data are unavailable."""
        ax.text(
            0.5,
            0.5,
            text,
            ha="center",
            va="center",
            transform=ax.transAxes,
            fontsize=10,
            color="red",
            bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.8),
        )

    def _save_results(self, results_df, fig, results_filename, fig_filename):
        """Save simulation metrics and figures."""

        results_dir = "results"
        if not os.path.exists(results_dir):
            os.makedirs(results_dir)
            if self.verbose:
                print(f"创建文件夹: {results_dir}")

        csv_path = os.path.join(results_dir, f"{results_filename}.csv")
        results_df.to_csv(csv_path, index=False)
        if self.verbose:
            print(f"结果已保存到: {csv_path}")

        fig_path = os.path.join(results_dir, f"{fig_filename}.png")
        fig.savefig(fig_path, dpi=300, bbox_inches="tight")
        if self.verbose:
            print(f"图形已保存到: {fig_path}")

        return csv_path, fig_path

    def print_summary(self, results_df):
        """Print a compact metrics summary."""

        for scenario_id in results_df["Scenario"].unique():
            scenario_data = results_df[results_df["Scenario"] == scenario_id]
            print(f"\n场景 {scenario_id}:")
            print("-" * 40)
            for _, row in scenario_data.iterrows():
                print(
                    f"  {row['Model']:12s}: MSE={row['MSE']:8.6f}, "
                    f"Wasserstein={row['Wasserstein']:8.6f}, "
                    f"Time={row['Training_Time']:6.2f}s"
                )

        finite_results = results_df[np.isfinite(results_df["MSE"])]
        if len(finite_results) > 0:
            best_mse = finite_results.loc[finite_results["MSE"].idxmin()]

        finite_results = results_df[np.isfinite(results_df["Wasserstein"])]
        if len(finite_results) > 0:
            best_wd = finite_results.loc[finite_results["Wasserstein"].idxmin()]


def run_comprehensive_simulation(
    scenario_ids=[1, 7, 10],
    model_names=["CDW", "CGAN", "Engression"],
    n_train=5000,
    n_test=1000,
    p=100,
    results_filename="simulation_results",
    fig_filename="simulation_visualization",
    show_plot=True,
    model_configs=None,
):
    """Run a comprehensive simulation with default settings."""

    sim = ComprehensiveSimulation(verbose=True)

    results_df, fig = sim.run_simulation(
        scenario_ids=scenario_ids,
        model_names=model_names,
        n_train=n_train,
        n_test=n_test,
        p=p,
        x_test_range=(-1, 1),
        n_test_points=15,
        samples_per_x=50,
        figsize=None,
        model_configs=model_configs,
        results_filename=results_filename,
        fig_filename=fig_filename,
    )

    sim.print_summary(results_df)

    if show_plot:
        plt.show()

    return results_df, fig
