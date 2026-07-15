import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from scipy.stats import gaussian_kde
from scipy.interpolate import interp1d
import time
import math
from tqdm import tqdm


def get_device():
    """Return the best available PyTorch device."""
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    elif torch.cuda.is_available():
        return torch.device("cuda")
    else:
        return torch.device("cpu")


os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"


class CosineAnnealingWR:
    def __init__(self, optimizer, T_0, T_mult=1, eta_min=0):
        self.optimizer = optimizer
        self.T_0 = T_0
        self.T_mult = T_mult
        self.eta_min = eta_min
        self.eta_max = optimizer.param_groups[0]["lr"]
        self.T_cur = 0

    def step(self):
        self.T_cur += 1
        if self.T_cur >= self.T_0:
            self.T_cur = 0
            self.T_0 = self.T_0 * self.T_mult

        lr = self.eta_min + 0.5 * (self.eta_max - self.eta_min) * (
            1 + math.cos(math.pi * self.T_cur / self.T_0)
        )

        for param_group in self.optimizer.param_groups:
            param_group["lr"] = lr

        return lr

    def get_last_lr(self):
        return [self.optimizer.param_groups[0]["lr"]]


class DensityRatioNet(nn.Module):
    def __init__(
        self,
        input_dim,
        hidden_dims=[128, 64],
        dropout_rate=0.1,
        activation=nn.LeakyReLU,
    ):
        super(DensityRatioNet, self).__init__()
        self.input_dim = input_dim

        layers = []
        prev_dim = input_dim

        for dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, dim))
            layers.append(activation(0.2))
            layers.append(nn.Dropout(dropout_rate))
            prev_dim = dim

        self.feature_extractor = nn.Sequential(*layers)
        self.output_layer = nn.Linear(prev_dim, 1)

        for m in self.modules():
            if isinstance(m, nn.Linear):
                fan_in = m.weight.size(1)
                bound = 1 / np.sqrt(fan_in)
                nn.init.uniform_(m.weight, -bound, bound)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        if not isinstance(x, torch.Tensor):
            x = torch.tensor(x, dtype=torch.float32)

        features = self.feature_extractor(x)

        return F.relu(self.output_layer(features)) + 1e-4


def train_density_ratio(
    model,
    X1,
    X2,
    epochs=500,
    batch_size=500,
    lr=0.002,
    weight_decay=1e-5,
    gradient_clip=0.5,
    patience=5,
    verbose=True,
):

    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")

        try:
            test_tensor = torch.ones(1).to(device)

        except Exception as e:
            print(f"MPS初始化失败，回退到CPU: {str(e)}")
            device = torch.device("cpu")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
        if verbose:
            print("使用 CUDA 加速训练")
    else:
        device = torch.device("cpu")
        if verbose:
            print("使用 CPU 训练")

    model = model.to(device)

    best_loss = float("inf")
    patience_counter = 0
    best_model_state = model.state_dict().copy()
    losses = [0] * epochs

    window_size = min(20, epochs // 5)
    loss_window = []

    X1_tensor = torch.tensor(X1, dtype=torch.float32)
    X2_tensor = torch.tensor(X2, dtype=torch.float32)

    batch_size = min(batch_size, X1.shape[0] // 2)
    batch_size = max(batch_size, 256)

    gen1 = DataLoader(
        TensorDataset(X1_tensor), batch_size=batch_size, shuffle=True, pin_memory=True
    )
    gen2 = DataLoader(
        TensorDataset(X2_tensor), batch_size=batch_size, shuffle=True, pin_memory=True
    )

    optimizer = optim.AdamW(
        model.parameters(),
        lr=lr,
        betas=(0.9, 0.98),
        weight_decay=weight_decay,
        eps=1e-5,
    )

    scheduler = CosineAnnealingWR(optimizer=optimizer, T_0=20, T_mult=2, eta_min=1e-6)

    if verbose:
        try:
            from IPython import get_ipython

            if get_ipython() is not None and "IPKernelApp" in get_ipython().config:
                from tqdm.notebook import tqdm as tqdm_nb

                pbar = tqdm_nb(range(epochs), desc="训练中")
            else:
                pbar = tqdm(range(epochs), desc="训练中")
        except (ImportError, AttributeError):
            pbar = tqdm(range(epochs), desc="训练中")

        epoch_iter = pbar
    else:

        epoch_iter = range(epochs)

    for epoch in epoch_iter:
        model.train()
        epoch_loss = 0
        n_batches = 0

        for (x1_batch,), (x2_batch,) in zip(gen1, cycle_dataloader(gen2)):
            x1_batch = x1_batch.to(device)
            x2_batch = x2_batch.to(device)

            optimizer.zero_grad()

            p1 = model(x1_batch)
            p2 = model(x2_batch)

            if torch.isnan(p1).any() or torch.isnan(p2).any():
                print("Warning: NaN detected in model output, skipping batch")
                continue

            mean_p1 = torch.mean(p1)
            mean_p2_squared = torch.mean(torch.pow(p2, 2))

            reg_term = 0.01 * (
                torch.mean(torch.pow(p1 - 1, 2)) + torch.mean(torch.pow(p2 - 1, 2))
            )

            loss = mean_p2_squared - 2 * mean_p1 + reg_term

            if torch.isnan(loss) or torch.isinf(loss):
                print("Warning: Invalid loss detected, skipping batch")
                continue
            loss.backward()

            grad_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), max_norm=gradient_clip
            )

            if grad_norm > 10.0:
                print(f"Warning: Large gradient norm {grad_norm:.2f}, skipping update")
                continue
            optimizer.step()

            epoch_loss += loss.item()
            n_batches += 1

        if n_batches == 0:
            print(f"Warning: No valid batches in epoch {epoch}, reinitializing model")
            model.apply(
                lambda m: m.reset_parameters()
                if hasattr(m, "reset_parameters")
                else None
            )
            continue

        avg_loss = epoch_loss / n_batches
        losses[epoch] = avg_loss

        loss_window.append(avg_loss)
        if len(loss_window) > window_size:
            loss_window.pop(0)

        avg_window_loss = sum(loss_window) / len(loss_window)

        scheduler.step()
        current_lr = scheduler.get_last_lr()[0]

        if len(loss_window) >= min(10, window_size):
            if avg_window_loss < best_loss * 0.998:
                best_loss = avg_window_loss
                patience_counter = 0
                best_model_state = model.state_dict().copy()
            else:
                patience_counter += 1

        if verbose:
            pbar.set_postfix(
                {
                    "loss": f"{avg_loss:.4f}",
                    "avg_loss": f"{avg_window_loss:.4f}",
                    "lr": f"{current_lr:.6f}",
                }
            )

        if patience_counter >= patience:
            if verbose:
                print(f"\n在epoch {epoch+1}提前停止训练 (移动平均损失: {avg_window_loss:.4f})")
            model.load_state_dict(best_model_state)
            break

    return {"model": model, "losses": losses[: epoch + 1], "best_loss": best_loss}


def cycle_dataloader(dataloader):
    """Yield batches indefinitely."""
    while True:
        for data in dataloader:
            yield data


def density_ratio(X1, X2, batch_size=500, learning_rate=0.002, verbose=True):
    """Fit the neural density-ratio estimator."""

    if X1.ndim == 1:
        X1 = X1.reshape(-1, 1)
    if X2.ndim == 1:
        X2 = X2.reshape(-1, 1)

    d = X1.shape[1]
    n = X1.shape[0]

    if n < 5000:

        hidden_dims = [50, 50]
        dropout_rate = 0.1
    elif n < 10000:

        hidden_dims = [96, 48]
        dropout_rate = 0.1
    else:

        hidden_dims = [128, 64]
        dropout_rate = 0.1

    model = DensityRatioNet(d, hidden_dims=hidden_dims, dropout_rate=dropout_rate)

    patience = max(10, min(20, int(n / 1000)))

    trained = train_density_ratio(
        model,
        X1,
        X2,
        patience=patience,
        batch_size=batch_size,
        lr=learning_rate,
        verbose=verbose,
    )
    return trained["model"]


def create_paired_df(D, p):
    """Construct all ordered pairs of distinct observations."""
    n = D.shape[0]
    total_cols = D.shape[1]
    result = np.zeros((n * (n - 1), total_cols))

    k = 0
    for i in range(n):
        for j in range(n):
            if i != j:
                result[k, :p] = D[i, :p]
                result[k, p:] = D[j, p:]
                k += 1

    return result


def log_progress(message):
    print(f"[{time.strftime('%H:%M:%S')}] {message}")


def cluster_based_sampling(D, p, max_pairs=50000, n_clusters=10, verbose=True):
    """Construct pairs with cluster-aware sampling."""
    n = D.shape[0]

    try:
        from sklearn.cluster import KMeans, MiniBatchKMeans

        if n > 10000:
            kmeans = MiniBatchKMeans(
                n_clusters=min(n_clusters, n // 5), random_state=42
            )
        else:
            kmeans = KMeans(n_clusters=min(n_clusters, n // 5), random_state=42)

        cluster_labels = kmeans.fit_predict(D)
        unique_clusters = np.unique(cluster_labels)
        n_effective_clusters = len(unique_clusters)

        cluster_to_indices = {}
        for i, label in enumerate(cluster_labels):
            if label not in cluster_to_indices:
                cluster_to_indices[label] = []
            cluster_to_indices[label].append(i)

        pairs_per_cluster = max(
            1,
            max_pairs
            // (
                n_effective_clusters * (n_effective_clusters - 1) + n_effective_clusters
            ),
        )

        sample_indices_i = []
        sample_indices_j = []

        for c1 in unique_clusters:
            for c2 in unique_clusters:
                if c1 != c2:
                    indices_c1 = cluster_to_indices[c1]
                    indices_c2 = cluster_to_indices[c2]

                    i_indices = np.random.choice(
                        indices_c1,
                        size=min(pairs_per_cluster, len(indices_c1)),
                        replace=len(indices_c1) < pairs_per_cluster,
                    )

                    j_indices = np.random.choice(
                        indices_c2,
                        size=min(pairs_per_cluster, len(indices_c2)),
                        replace=len(indices_c2) < pairs_per_cluster,
                    )

                    sample_indices_i.extend(i_indices)
                    sample_indices_j.extend(j_indices)

        intra_cluster_samples = max(1, max_pairs // 10)
        for c in unique_clusters:
            indices = cluster_to_indices[c]
            if len(indices) > 1:
                n_intra_pairs = min(
                    intra_cluster_samples // n_effective_clusters,
                    len(indices) * (len(indices) - 1) // 2,
                )

                if n_intra_pairs > 0:
                    for _ in range(n_intra_pairs):
                        i, j = np.random.choice(indices, size=2, replace=False)
                        sample_indices_i.append(i)
                        sample_indices_j.append(j)

        sample_indices_i = np.array(sample_indices_i)
        sample_indices_j = np.array(sample_indices_j)

        if len(sample_indices_i) > max_pairs:
            idx = np.random.choice(len(sample_indices_i), size=max_pairs, replace=False)
            sample_indices_i = sample_indices_i[idx]
            sample_indices_j = sample_indices_j[idx]

        D_new = np.zeros((len(sample_indices_i), D.shape[1]))
        D_new[:, :p] = D[sample_indices_i, :p]
        D_new[:, p:] = D[sample_indices_j, p:]

        return D_new

    except ImportError:
        if verbose:
            log_progress("无法导入scikit-learn，回退到距离采样策略")
        return distance_based_sampling(D, p, max_pairs, verbose)


def distance_based_sampling(D, p, max_pairs=50000, verbose=True):
    """Construct pairs from nearby, distant, and random observations."""
    n = D.shape[0]

    if verbose:
        log_progress("使用基于距离的采样策略")

    try:

        from scipy.spatial.distance import pdist, squareform

        if verbose:
            log_progress("计算样本间距离...")

        X_dist = squareform(pdist(D[:, :p]))

        k_nearest = min(5, n - 1)
        k_farthest = min(5, n - 1)

        nearest_pairs = []
        farthest_pairs = []

        for i in range(n):

            distances = X_dist[i]
            sorted_indices = np.argsort(distances)

            sorted_indices = sorted_indices[sorted_indices != i]

            nearest = sorted_indices[:k_nearest]
            for j in nearest:
                nearest_pairs.append((i, j))

            farthest = sorted_indices[-k_farthest:]
            for j in farthest:
                farthest_pairs.append((i, j))

        random_pairs_count = min(
            max_pairs - len(nearest_pairs) - len(farthest_pairs), n * (n - 1) // 4
        )

        if random_pairs_count > 0:

            random_i = np.random.randint(0, n, size=random_pairs_count)
            random_j = np.random.randint(0, n, size=random_pairs_count)

            same_indices = random_i == random_j
            while np.any(same_indices):
                random_j[same_indices] = np.random.randint(
                    0, n, size=np.sum(same_indices)
                )
                same_indices = random_i == random_j

            random_pairs = list(zip(random_i, random_j))
        else:
            random_pairs = []

        all_pairs = nearest_pairs + farthest_pairs + random_pairs

        if len(all_pairs) > max_pairs:
            selected_indices = np.random.choice(
                len(all_pairs), max_pairs, replace=False
            )
            all_pairs = [all_pairs[i] for i in selected_indices]

    except ImportError:
        if verbose:
            log_progress("无法导入scipy，回退到随机采样策略")
        return random_sampling(D, p, max_pairs, verbose)

    D_new = np.zeros((len(all_pairs), D.shape[1]))
    for k, (i, j) in enumerate(all_pairs):
        D_new[k, :p] = D[i, :p]
        D_new[k, p:] = D[j, p:]

    return D_new


def information_based_sampling(D, p, max_pairs=50000, verbose=True):
    """Construct pairs with rarity-weighted sampling."""
    n = D.shape[0]

    if verbose:
        log_progress("使用基于信息量的采样策略")

    try:

        from scipy.spatial.distance import pdist, squareform

        X_dist = squareform(pdist(D[:, :p]))
        rarity_scores = X_dist.mean(axis=1)

        rarity_scores = (rarity_scores - rarity_scores.min()) / (
            rarity_scores.max() - rarity_scores.min() + 1e-10
        )

        y_data = D[:, p:]
        try:
            from sklearn.neighbors import KernelDensity

            y_rarity = np.zeros(n)
            for col in range(y_data.shape[1]):
                y_col = y_data[:, col].reshape(-1, 1)
                kde = KernelDensity(bandwidth=0.1).fit(y_col)
                log_dens = kde.score_samples(y_col)

                col_rarity = -log_dens

                col_rarity = (col_rarity - col_rarity.min()) / (
                    col_rarity.max() - col_rarity.min() + 1e-10
                )
                y_rarity += col_rarity

            if y_data.shape[1] > 0:
                y_rarity /= y_data.shape[1]
        except ImportError:

            y_rarity = np.zeros(n)
            for col in range(y_data.shape[1]):
                y_col = y_data[:, col]
                q25, q75 = np.percentile(y_col, [25, 75])
                iqr = q75 - q25

                col_rarity = np.abs(y_col - np.median(y_col)) / (iqr + 1e-10)

                col_rarity = (col_rarity - col_rarity.min()) / (
                    col_rarity.max() - col_rarity.min() + 1e-10
                )
                y_rarity += col_rarity

            if y_data.shape[1] > 0:
                y_rarity /= y_data.shape[1]

        combined_rarity = (rarity_scores + y_rarity) / 2

        n_bins = min(10, n // 10)
        if n_bins == 0:
            n_bins = 1

        sample_bins = []
        for i in range(n_bins):
            lower = i / n_bins
            upper = (i + 1) / n_bins
            bin_indices = np.where(
                (combined_rarity >= lower) & (combined_rarity < upper)
            )[0]
            if len(bin_indices) > 0:
                sample_bins.append(bin_indices)

        if n_bins > 0 and combined_rarity.max() >= upper:
            most_rare = np.where(combined_rarity >= upper)[0]
            if len(most_rare) > 0:
                sample_bins.append(most_rare)

        all_pairs = []

        if sample_bins:
            bin_weights = np.arange(1, len(sample_bins) + 1)
            bin_weights = bin_weights / np.sum(bin_weights)
            pairs_per_bin = np.round(bin_weights * max_pairs).astype(int)

            for bin_idx, bin_indices in enumerate(sample_bins):
                n_bin_pairs = min(pairs_per_bin[bin_idx], len(bin_indices) * (n - 1))

                if n_bin_pairs <= 0:
                    continue

                for _ in range(n_bin_pairs):
                    i = np.random.choice(bin_indices)

                    j_candidates = np.arange(n)
                    j_candidates = j_candidates[j_candidates != i]

                    j_weights = combined_rarity[j_candidates]
                    j_weights = j_weights / np.sum(j_weights)
                    j = np.random.choice(j_candidates, p=j_weights)
                    all_pairs.append((i, j))

        remaining_pairs = max_pairs - len(all_pairs)
        if remaining_pairs > 0:
            for _ in range(remaining_pairs):
                i = np.random.randint(0, n)
                j = np.random.randint(0, n)
                while i == j:
                    j = np.random.randint(0, n)
                all_pairs.append((i, j))

    except (ImportError, Exception) as e:
        if verbose:
            log_progress(f"信息采样策略出错: {str(e)}，回退到随机采样")
        return random_sampling(D, p, max_pairs, verbose)

    D_new = np.zeros((len(all_pairs), D.shape[1]))
    for k, (i, j) in enumerate(all_pairs):
        D_new[k, :p] = D[i, :p]
        D_new[k, p:] = D[j, p:]

    if verbose:
        log_progress(f"通过信息量采样生成了 {len(all_pairs)} 个配对样本")

    return D_new


def random_sampling(D, p, max_pairs=100000, verbose=False):
    """Construct a random subset of observation pairs."""
    n = D.shape[0]

    if verbose:
        log_progress("使用随机采样策略")

    sample_size = min(max_pairs, n * (n - 1))

    i_indices = np.random.choice(n, size=sample_size)
    j_indices = np.random.choice(n, size=sample_size)

    same_indices = i_indices == j_indices
    while np.any(same_indices):
        j_indices[same_indices] = np.random.randint(0, n, size=np.sum(same_indices))
        same_indices = i_indices == j_indices

    D_new = np.zeros((sample_size, D.shape[1]))
    D_new[:, :p] = D[i_indices, :p]
    D_new[:, p:] = D[j_indices, p:]

    if verbose:
        log_progress(f"通过随机采样生成了 {sample_size} 个配对样本")

    return D_new


def full_sampling(D, p, verbose=True):
    """Construct every ordered pair of distinct observations."""
    n = D.shape[0]

    if verbose:
        sample_size = n * (n - 1)
        if sample_size > 1_000_000:
            log_progress(f"警告: 使用全量采样策略生成 {sample_size:,} 个配对，可能会占用大量内存")
        else:
            log_progress(f"使用全量采样策略生成 {sample_size} 个配对")

    D_new = create_paired_df(D, p)

    if verbose:
        log_progress(f"通过全量采样生成了 {D_new.shape[0]} 个配对样本")

    return D_new


def CDW_weight_est(X_train, Y_train, verbose=True, batch_size=500, learning_rate=0.002):
    """Fit the conditional distribution weighting function."""

    start_time = time.time()

    if not isinstance(X_train, np.ndarray):
        X_train = np.array(X_train)
    if not isinstance(Y_train, np.ndarray):
        Y_train = np.array(Y_train)

    if len(Y_train.shape) == 1:
        Y_train = Y_train.reshape(-1, 1)

    p = X_train.shape[1]
    n = X_train.shape[0]
    max_pairs = min(n * 20, 100000)

    D = np.hstack([X_train, Y_train])
    D_new = random_sampling(D, p, max_pairs)

    dre_model = density_ratio(
        D, D_new, batch_size=batch_size, learning_rate=learning_rate, verbose=verbose
    )

    end_time = time.time()

    device = get_device()
    dre_model = dre_model.to(device)

    def weight_function(x, Y_impute):

        if np.isscalar(x):
            x = np.zeros(p)
        elif isinstance(x, list):
            x = np.array(x)

        if len(x.shape) == 1 and x.shape[0] == p:
            x = x.reshape(1, -1)

        Y_impute = np.array(Y_impute)
        if len(Y_impute.shape) == 1:
            Y_impute = Y_impute.reshape(-1, 1)

        n = Y_impute.shape[0]
        x_matrix = np.tile(x, (n, 1))
        D_new = np.hstack((x_matrix, Y_impute))

        with torch.no_grad():
            if hasattr(dre_model, "eval"):
                dre_model.eval()

            pred_ratio = []
            for i in range(0, n, batch_size):
                batch = D_new[i : i + batch_size]
                batch_tensor = torch.tensor(batch, dtype=torch.float32).to(device)
                batch_pred = dre_model(batch_tensor).cpu().numpy().flatten()
                pred_ratio.append(batch_pred)

            if len(pred_ratio) > 1:
                pred_ratio = np.concatenate(pred_ratio)
            else:
                pred_ratio = pred_ratio[0]

        pred_ratio = pred_ratio / np.sum(pred_ratio)

        return pred_ratio

    return weight_function


def CDW_cdf_est(X_train, Y_train, Y_impute):
    """Build a conditional cumulative distribution estimator."""
    Y_impute = np.array(Y_impute).flatten()
    weight_model = CDW_weight_est(X_train, Y_train, verbose=False)

    def cdf_function(x, y):
        weights = weight_model(x, Y_impute)

        condition = Y_impute < y
        return np.sum(condition * weights)

    return cdf_function


class CDW:
    """Conditional distribution weighting estimator and sampler."""

    def __init__(
        self,
        X_train,
        Y_train,
        Y_impute=None,
        verbose=True,
        normalize_X=False,
        extrapolate=0,
        batch_size=500,
        learning_rate=0.001,
    ):

        self.X_train_raw = np.asarray(X_train)
        self.Y_train = np.asarray(Y_train)

        self.extrapolate = extrapolate
        self.batch_size = batch_size
        self.learning_rate = learning_rate

        self.normalize_X = normalize_X
        if self.normalize_X:
            if verbose:
                log_progress("对X进行标准化处理...")

            self.X_mean = np.mean(self.X_train_raw, axis=0)
            self.X_std = np.std(self.X_train_raw, axis=0)

            self.X_std[self.X_std < 1e-10] = 1.0

            self.X_train = (self.X_train_raw - self.X_mean) / self.X_std
        else:
            self.X_train = self.X_train_raw
            self.X_mean = None
            self.X_std = None

        if len(self.Y_train.shape) == 1:
            self.Y_train = self.Y_train.reshape(-1, 1)

        if Y_impute is None:
            self.Y_impute = self.Y_train
        else:
            self.Y_impute = np.asarray(Y_impute)
            if len(self.Y_impute.shape) == 1:
                self.Y_impute = self.Y_impute.reshape(-1, 1)

        nn_training_start_time = time.time()

        if verbose:
            log_progress("训练权重模型...")
        self.weight_model = CDW_weight_est(
            self.X_train,
            self.Y_train,
            batch_size=self.batch_size,
            learning_rate=self.learning_rate,
            verbose=verbose,
        )
        nn_training_end_time = time.time()
        self.nn_training_time = nn_training_end_time - nn_training_start_time

        self._fit_marginal_cdf()

        self.p = self.X_train.shape[1]
        self.q = self.Y_train.shape[1]
        self.verbose = verbose

    def _normalize_x(self, x):
        """Normalize a covariate value with the training scale."""
        if not self.normalize_X or self.X_mean is None:
            return x

        if np.isscalar(x) or isinstance(x, list):
            x = np.array(x)

        if len(x.shape) == 1:
            return (x - self.X_mean) / self.X_std
        else:
            return (x - self.X_mean.reshape(1, -1)) / self.X_std.reshape(1, -1)

    def _fit_marginal_cdf(self):
        """Fit the marginal response distribution by kernel smoothing."""
        y_flat = self.Y_train.flatten()
        n = len(y_flat)

        if n > 10000:

            sample_size = 10000
            indices = np.random.choice(n, sample_size, replace=False)
            y_sample = y_flat[indices]

            dists = []
            for i in range(min(1000, sample_size)):
                dists.extend(np.abs(y_sample[i] - y_sample[i + 1 :]).tolist())
            median_dist = np.median(dists)
        else:

            dists = []
            for i in range(n - 1):
                dists.extend(np.abs(y_flat[i] - y_flat[i + 1 :]).tolist())
            median_dist = np.median(dists)

        self.bandwidth = median_dist * 0.9 * n ** (-1 / 5)

        self.y_grid = np.linspace(
            y_flat.min() - 3 * self.bandwidth, y_flat.max() + 3 * self.bandwidth, 1000
        )

        try:
            self.kde = gaussian_kde(y_flat, bw_method=self.bandwidth)

            self.y_pdf = self.kde(self.y_grid)
            self.y_cdf = np.cumsum(self.y_pdf) / np.sum(self.y_pdf)

            self.marginal_cdf_func = interp1d(
                self.y_grid, self.y_cdf, bounds_error=False, fill_value=(0, 1)
            )

            eps = 1e-10
            unique_cdf = []
            unique_y = []
            prev_cdf = -np.inf

            for i in range(len(self.y_cdf)):
                if self.y_cdf[i] > prev_cdf + eps:
                    unique_cdf.append(self.y_cdf[i])
                    unique_y.append(self.y_grid[i])
                    prev_cdf = self.y_cdf[i]

            if unique_cdf[0] > 0:
                unique_cdf.insert(0, 0)
                unique_y.insert(0, self.y_grid[0])
            if unique_cdf[-1] < 1:
                unique_cdf.append(1)
                unique_y.append(self.y_grid[-1])

            self.marginal_inv_cdf_func = interp1d(
                unique_cdf,
                unique_y,
                bounds_error=False,
                fill_value=(self.y_grid[0], self.y_grid[-1]),
            )
        except Exception as e:
            print(f"KDE估计失败: {e}, 使用经验分布作为回退方案")
            self._use_empirical_distribution()

    def _use_empirical_distribution(self):
        """Use the empirical response distribution as a fallback."""
        y_flat = self.Y_train.flatten()
        y_sorted = np.sort(y_flat)
        ecdf = np.arange(1, len(y_sorted) + 1) / len(y_sorted)

        self.marginal_cdf_func = interp1d(
            y_sorted, ecdf, bounds_error=False, fill_value=(0, 1)
        )

        self.marginal_inv_cdf_func = interp1d(
            ecdf, y_sorted, bounds_error=False, fill_value=(y_sorted[0], y_sorted[-1])
        )

    def weights(self, x, Y_values=None):
        """Evaluate conditional distribution weights."""

        x_norm = self._normalize_x(x)

        if Y_values is None:
            Y_values = self.Y_impute
        return self.weight_model(x_norm, Y_values)

    def cdf(self, x, y):
        """Estimate the conditional cumulative distribution function."""

        x_norm = self._normalize_x(x)

        weights = self.weights(x_norm, self.Y_impute)

        if hasattr(y, "__len__") and not isinstance(y, str):

            y_flat = self.Y_impute.flatten()
            results = []
            for y_val in y:
                condition = y_flat <= y_val
                results.append(np.sum(condition * weights))
            return np.array(results)
        else:

            condition = self.Y_impute.flatten() <= y
            return np.sum(condition * weights)

    def generate(
        self, x, method="importance", size=100, random_state=None, extrapolate=None
    ):
        """Generate samples from the fitted conditional distribution."""

        x_norm = self._normalize_x(x)

        use_extrapolate = extrapolate if extrapolate is not None else self.extrapolate

        if random_state is not None:
            np.random.seed(random_state)

        if method == "importance":

            weights = self.weights(x_norm, self.Y_impute)
            indices = np.random.choice(len(weights), size=size, p=weights)
            return self.Y_impute[indices].flatten()

        elif method == "inverse":

            u_samples = np.random.uniform(0.001, 0.999, size=size * 5)

            candidate_samples = self.marginal_inv_cdf_func(u_samples).reshape(-1, 1)

            y_range = np.max(self.Y_train) - np.min(self.Y_train)
            noise_scale = y_range * 0.02
            noise = np.random.normal(0, noise_scale, size=candidate_samples.shape)
            candidate_samples += noise

            if use_extrapolate > 0:
                y_min, y_max = np.min(self.Y_train), np.max(self.Y_train)
                y_range = y_max - y_min

                n_extra = size // 10
                extrapolated_samples = []

                low_samples = y_min - np.abs(
                    np.random.exponential(
                        scale=y_range * use_extrapolate, size=n_extra // 2
                    )
                ).reshape(-1, 1)
                extrapolated_samples.append(low_samples)

                high_samples = y_max + np.abs(
                    np.random.exponential(
                        scale=y_range * use_extrapolate, size=n_extra // 2
                    )
                ).reshape(-1, 1)
                extrapolated_samples.append(high_samples)

                extrapolated_samples = np.vstack(extrapolated_samples)
                candidate_samples = np.vstack([candidate_samples, extrapolated_samples])

            weights = self.weights(x_norm, candidate_samples)

            selected_indices = np.random.choice(
                len(weights), size=size, replace=True, p=weights / np.sum(weights)
            )
            return candidate_samples[selected_indices].flatten()
        else:
            raise ValueError(f"未知的生成方法: {method}, 请使用 'importance' 或 'inverse'")
