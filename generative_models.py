import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import torch.nn.functional as F
from tqdm import tqdm
import math


def get_device():
    """Return the best available PyTorch device."""
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    elif torch.cuda.is_available():
        return torch.device("cuda")
    else:
        return torch.device("cpu")


class CGAN:
    """Conditional generative adversarial network for conditional sampling."""

    def __init__(
        self,
        X_train,
        Y_train,
        epochs=300,
        batch_size=256,
        latent_dim=64,
        lr_g=0.0002,
        lr_d=0.0004,
        beta1=0.5,
        beta2=0.999,
        hidden_dim_g=128,
        hidden_dim_d=128,
        n_layers_g=2,
        n_layers_d=2,
        dropout=0.3,
        label_smoothing=0.1,
        patience=25,
        gradient_penalty=False,
        gp_weight=10.0,
        verbose=True,
    ):

        self.X_train = np.asarray(X_train, dtype=np.float32)
        self.Y_train = np.asarray(Y_train, dtype=np.float32)
        self.latent_dim = latent_dim
        self.verbose = verbose
        self.patience = patience
        self.label_smoothing = label_smoothing
        self.gradient_penalty = False

        if len(self.Y_train.shape) == 1:
            self.Y_train = self.Y_train.reshape(-1, 1)

        self.device = get_device()
        if self.verbose:
            print(f"FixedCGAN使用设备: {self.device}")

        self.X_mean = self.X_train.mean(axis=0, keepdims=True)
        self.X_std = self.X_train.std(axis=0, keepdims=True) + 1e-8
        self.Y_mean = self.Y_train.mean(axis=0, keepdims=True)
        self.Y_std = self.Y_train.std(axis=0, keepdims=True) + 1e-8

        X_norm = (self.X_train - self.X_mean) / self.X_std
        Y_norm = (self.Y_train - self.Y_mean) / self.Y_std

        self.X_train_tensor = torch.FloatTensor(X_norm).to(self.device)
        self.Y_train_tensor = torch.FloatTensor(Y_norm).to(self.device)

        self.x_dim = self.X_train.shape[1]
        self.generator = self._create_simple_generator(
            hidden_dim_g, n_layers_g, dropout
        ).to(self.device)
        self.discriminator = self._create_simple_discriminator(
            hidden_dim_d, n_layers_d, dropout
        ).to(self.device)

        self._train_simple_gan(epochs, batch_size, lr_g, lr_d, beta1, beta2)

        self.sample_cache = {}
        self._warm_up_cache()

    def _create_simple_generator(self, hidden_dim, n_layers, dropout):
        class SimpleGenerator(nn.Module):
            def __init__(self, latent_dim, x_dim, hidden_dim, n_layers, dropout):
                super(SimpleGenerator, self).__init__()
                self.latent_dim = latent_dim
                self.x_dim = x_dim

                input_dim = latent_dim + x_dim

                layers = []
                current_dim = input_dim

                layers.extend(
                    [
                        nn.Linear(current_dim, hidden_dim),
                        nn.BatchNorm1d(hidden_dim),
                        nn.ReLU(inplace=True),
                    ]
                )
                current_dim = hidden_dim

                for i in range(n_layers - 1):
                    layers.extend(
                        [
                            nn.Linear(current_dim, hidden_dim),
                            nn.BatchNorm1d(hidden_dim),
                            nn.ReLU(inplace=True),
                            nn.Dropout(dropout),
                        ]
                    )

                layers.extend(
                    [
                        nn.Linear(hidden_dim, hidden_dim // 2),
                        nn.ReLU(inplace=True),
                        nn.Linear(hidden_dim // 2, 1),
                    ]
                )

                self.model = nn.Sequential(*layers)

                self.apply(self._init_weights)

            def _init_weights(self, m):
                if isinstance(m, nn.Linear):
                    nn.init.normal_(m.weight, 0.0, 0.02)
                    if m.bias is not None:
                        nn.init.constant_(m.bias, 0)
                elif isinstance(m, nn.BatchNorm1d):
                    nn.init.normal_(m.weight, 1.0, 0.02)
                    nn.init.constant_(m.bias, 0)

            def forward(self, noise, x):

                x_combined = torch.cat([noise, x], dim=1)
                return self.model(x_combined)

        return SimpleGenerator(
            self.latent_dim, self.x_dim, hidden_dim, n_layers, dropout
        )

    def _create_simple_discriminator(self, hidden_dim, n_layers, dropout):
        class SimpleDiscriminator(nn.Module):
            def __init__(self, x_dim, hidden_dim, n_layers, dropout):
                super(SimpleDiscriminator, self).__init__()

                input_dim = 1 + x_dim

                layers = []
                current_dim = input_dim

                layers.extend(
                    [
                        nn.Linear(current_dim, hidden_dim),
                        nn.LeakyReLU(0.2, inplace=True),
                        nn.Dropout(dropout),
                    ]
                )
                current_dim = hidden_dim

                for i in range(n_layers - 1):
                    layers.extend(
                        [
                            nn.Linear(current_dim, hidden_dim),
                            nn.LeakyReLU(0.2, inplace=True),
                            nn.Dropout(dropout),
                        ]
                    )

                layers.extend([nn.Linear(hidden_dim, 1), nn.Sigmoid()])

                self.model = nn.Sequential(*layers)

                self.apply(self._init_weights)

            def _init_weights(self, m):
                if isinstance(m, nn.Linear):
                    nn.init.normal_(m.weight, 0.0, 0.02)
                    if m.bias is not None:
                        nn.init.constant_(m.bias, 0)

            def forward(self, y, x):
                x_combined = torch.cat([y, x], dim=1)
                return self.model(x_combined)

        return SimpleDiscriminator(self.x_dim, hidden_dim, n_layers, dropout)

    def _train_simple_gan(self, epochs, batch_size, lr_g, lr_d, beta1, beta2):

        dataset = TensorDataset(self.X_train_tensor, self.Y_train_tensor)
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=0,
            pin_memory=False,
            drop_last=True,
        )

        adversarial_loss = nn.BCELoss()

        optimizer_G = optim.Adam(
            self.generator.parameters(), lr=lr_g, betas=(beta1, beta2)
        )
        optimizer_D = optim.Adam(
            self.discriminator.parameters(), lr=lr_d, betas=(beta1, beta2)
        )

        scheduler_G = optim.lr_scheduler.ExponentialLR(optimizer_G, gamma=0.99)
        scheduler_D = optim.lr_scheduler.ExponentialLR(optimizer_D, gamma=0.99)

        best_g_loss = float("inf")
        patience_counter = 0
        min_epochs = max(50, epochs // 4)

        g_losses = []
        d_losses = []
        d_real_accs = []
        d_fake_accs = []

        if self.verbose:
            print(f"开始SimpleCGAN训练")
            print(f"最小训练轮数: {min_epochs}, 梯度惩罚: {self.gradient_penalty}")
            pbar = tqdm(total=epochs, desc="SimpleCGAN训练")

        for epoch in range(epochs):
            epoch_d_loss = 0
            epoch_g_loss = 0
            epoch_d_real_acc = 0
            epoch_d_fake_acc = 0
            num_batches = 0

            for x_batch, y_batch in dataloader:
                current_batch_size = x_batch.size(0)

                if self.label_smoothing > 0:
                    real_labels = torch.ones(current_batch_size, 1) * (
                        1.0 - self.label_smoothing
                    )
                    fake_labels = (
                        torch.zeros(current_batch_size, 1) + self.label_smoothing
                    )
                else:
                    real_labels = torch.ones(current_batch_size, 1)
                    fake_labels = torch.zeros(current_batch_size, 1)

                real_labels = real_labels.to(self.device)
                fake_labels = fake_labels.to(self.device)

                optimizer_D.zero_grad()

                real_validity = self.discriminator(y_batch, x_batch)
                real_loss = adversarial_loss(real_validity, real_labels)

                z = torch.randn(current_batch_size, self.latent_dim, device=self.device)
                gen_y = self.generator(z, x_batch)
                fake_validity = self.discriminator(gen_y.detach(), x_batch)
                fake_loss = adversarial_loss(fake_validity, fake_labels)

                d_loss = (real_loss + fake_loss) / 2
                d_loss.backward()

                torch.nn.utils.clip_grad_norm_(
                    self.discriminator.parameters(), max_norm=1.0
                )
                optimizer_D.step()

                optimizer_G.zero_grad()

                z = torch.randn(current_batch_size, self.latent_dim, device=self.device)
                gen_y = self.generator(z, x_batch)
                validity = self.discriminator(gen_y, x_batch)
                g_loss = adversarial_loss(validity, real_labels)

                if current_batch_size > 1:
                    gen_std = torch.std(gen_y)
                    diversity_penalty = torch.exp(-gen_std)
                    g_loss += 0.01 * diversity_penalty

                g_loss.backward()

                torch.nn.utils.clip_grad_norm_(
                    self.generator.parameters(), max_norm=1.0
                )
                optimizer_G.step()

                d_real_acc = ((real_validity > 0.5).float()).mean().item()
                d_fake_acc = ((fake_validity < 0.5).float()).mean().item()

                epoch_d_loss += d_loss.item()
                epoch_g_loss += g_loss.item()
                epoch_d_real_acc += d_real_acc
                epoch_d_fake_acc += d_fake_acc
                num_batches += 1

            if epoch % 20 == 0:
                scheduler_G.step()
                scheduler_D.step()

            if num_batches > 0:
                avg_d_loss = epoch_d_loss / num_batches
                avg_g_loss = epoch_g_loss / num_batches
                avg_d_real_acc = epoch_d_real_acc / num_batches
                avg_d_fake_acc = epoch_d_fake_acc / num_batches
            else:
                avg_d_loss = avg_g_loss = avg_d_real_acc = avg_d_fake_acc = 0

            g_losses.append(avg_g_loss)
            d_losses.append(avg_d_loss)
            d_real_accs.append(avg_d_real_acc)
            d_fake_accs.append(avg_d_fake_acc)

            if self.verbose:
                pbar.set_postfix(
                    {
                        "D_loss": f"{avg_d_loss:.4f}",
                        "G_loss": f"{avg_g_loss:.4f}",
                        "D_real_acc": f"{avg_d_real_acc:.3f}",
                        "D_fake_acc": f"{avg_d_fake_acc:.3f}",
                        "patience": f"{patience_counter}/{self.patience}",
                    }
                )
                pbar.update(1)

            if epoch >= min_epochs:

                d_balance = abs(avg_d_real_acc - 0.8) + abs(avg_d_fake_acc - 0.8)

                if avg_g_loss < best_g_loss * 0.99 and d_balance < 0.3:
                    best_g_loss = avg_g_loss
                    patience_counter = 0

                    self.best_generator_state = self.generator.state_dict().copy()
                    self.best_discriminator_state = (
                        self.discriminator.state_dict().copy()
                    )
                else:
                    patience_counter += 1

                if patience_counter >= self.patience:
                    if self.verbose:
                        pbar.write(f"在epoch {epoch+1}提前停止训练")

                    if hasattr(self, "best_generator_state"):
                        self.generator.load_state_dict(self.best_generator_state)
                        self.discriminator.load_state_dict(
                            self.best_discriminator_state
                        )
                    break

        if self.verbose:
            pbar.close()
            print("SimpleCGAN训练完成!")
            print(f"最终生成器损失: {g_losses[-1]:.4f}")
            print(f"最终判别器损失: {d_losses[-1]:.4f}")
            print(f"判别器真实样本准确率: {d_real_accs[-1]:.3f}")
            print(f"判别器假样本准确率: {d_fake_accs[-1]:.3f}")

    def _warm_up_cache(self):

        if len(self.X_train) > 50:
            sample_indices = np.linspace(0, len(self.X_train) - 1, 5, dtype=int)
            for idx in sample_indices:
                x_sample = self.X_train[idx : idx + 1]
                cache_key = tuple(x_sample.flatten())
                if cache_key not in self.sample_cache:
                    samples = self._generate_samples(x_sample, size=300)
                    if len(samples) > 0:
                        self.sample_cache[cache_key] = samples

    def _generate_samples(self, x, size=100):

        if len(x.shape) == 1:
            x = x.reshape(1, -1)

        x_norm = (x - self.X_mean) / self.X_std
        x_tensor = torch.FloatTensor(x_norm).to(self.device)

        self.generator.eval()
        with torch.no_grad():
            samples_list = []

            batch_size = min(100, size)
            num_batches = (size + batch_size - 1) // batch_size

            for i in range(num_batches):
                current_size = min(batch_size, size - i * batch_size)

                noise_scales = [0.8, 1.0, 1.2, 1.5]
                scale = noise_scales[i % len(noise_scales)]
                z = (
                    torch.randn(current_size, self.latent_dim, device=self.device)
                    * scale
                )

                x_repeated = x_tensor.repeat(current_size, 1)
                gen_y_norm = self.generator(z, x_repeated)

                gen_y = gen_y_norm.cpu().numpy() * self.Y_std + self.Y_mean
                samples_list.append(gen_y.flatten())

            all_samples = np.concatenate(samples_list)

        valid_mask = np.isfinite(all_samples)
        valid_samples = all_samples[valid_mask] if np.any(valid_mask) else np.array([])

        if len(valid_samples) < size * 0.8:
            if self.verbose:
                print(f"警告：生成的有效样本数量较少 ({len(valid_samples)}/{size})")

        return valid_samples

    def generate(self, x, size=100):
        """Generate samples from the fitted conditional distribution."""
        if isinstance(x, (int, float)):
            x = np.array([x])

        if len(x.shape) == 1:
            x = x.reshape(1, -1)

        cache_key = tuple(x.flatten())
        if cache_key in self.sample_cache:
            cached_samples = self.sample_cache[cache_key]
            if len(cached_samples) >= size:
                indices = np.random.choice(
                    len(cached_samples), size=size, replace=False
                )
                return cached_samples[indices]

        samples = self._generate_samples(x, size)

        if len(samples) > 0:
            if cache_key in self.sample_cache:

                self.sample_cache[cache_key] = np.concatenate(
                    [self.sample_cache[cache_key], samples]
                )
            else:
                self.sample_cache[cache_key] = samples

        return samples

    def cdf(self, x, y, n_samples=1000):
        """Estimate the conditional cumulative distribution function."""
        if isinstance(x, (int, float)):
            x = np.array([x])

        if len(x.shape) == 1:
            x = x.reshape(1, -1)

        cache_key = tuple(x.flatten())

        if cache_key not in self.sample_cache:
            samples = self._generate_samples(x, size=n_samples)
            if len(samples) > 0:
                self.sample_cache[cache_key] = samples
            else:

                if self.verbose:
                    print("警告：无法生成样本，使用默认CDF值")
                return 0.5 if np.isscalar(y) else np.full_like(y, 0.5)

        samples = self.sample_cache[cache_key]

        if len(samples) < n_samples * 0.8:
            additional_samples = self._generate_samples(
                x, size=n_samples - len(samples)
            )
            if len(additional_samples) > 0:
                samples = np.concatenate([samples, additional_samples])
                self.sample_cache[cache_key] = samples

        if hasattr(y, "__len__") and not isinstance(y, str):
            y_array = np.asarray(y)
            samples_expanded = samples[:, np.newaxis]
            y_expanded = y_array[np.newaxis, :]
            return np.mean(samples_expanded <= y_expanded, axis=0)
        else:
            return np.mean(samples <= y)


class CVAE:
    """Conditional variational autoencoder for conditional sampling."""

    def __init__(
        self,
        X_train,
        Y_train,
        latent_dim=48,
        hidden_dim=160,
        n_layers=2,
        dropout=0.15,
        beta=0.8,
        beta_anneal=True,
        epochs=500,
        batch_size=256,
        learning_rate=0.001,
        weight_decay=1e-5,
        patience=80,
        min_epochs=100,
        use_residual=True,
        activation="leaky_relu",
        use_batch_norm=True,
        verbose=True,
    ):

        self.verbose = verbose

        self.X_train = np.asarray(X_train, dtype=np.float32)
        self.Y_train = np.asarray(Y_train, dtype=np.float32)

        if len(self.Y_train.shape) == 1:
            self.Y_train = self.Y_train.reshape(-1, 1)

        self.device = get_device()
        if self.verbose:
            print(f"CVAE使用设备: {self.device}")

        self.X_mean = np.mean(self.X_train, axis=0, keepdims=True)
        self.X_std = np.std(self.X_train, axis=0, keepdims=True) + 1e-8
        self.Y_mean = np.mean(self.Y_train, axis=0, keepdims=True)
        self.Y_std = np.std(self.Y_train, axis=0, keepdims=True) + 1e-8

        X_norm = (self.X_train - self.X_mean) / self.X_std
        Y_norm = (self.Y_train - self.Y_mean) / self.Y_std

        self.X_train_tensor = torch.FloatTensor(X_norm).to(self.device)
        self.Y_train_tensor = torch.FloatTensor(Y_norm).to(self.device)

        self.x_dim = self.X_train.shape[1]
        self.y_dim = self.Y_train.shape[1]
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim
        self.n_layers = n_layers
        self.dropout = dropout
        self.beta = beta
        self.beta_anneal = beta_anneal
        self.patience = patience
        self.min_epochs = min_epochs
        self.use_residual = use_residual
        self.activation_type = activation
        self.use_batch_norm = use_batch_norm

        self.activation = self._get_activation(activation)

        self._build_enhanced_network()

        self._train_enhanced_cvae(epochs, batch_size, learning_rate, weight_decay)

        self.sample_cache = {}

    def _get_activation(self, activation_name):

        if activation_name == "relu":
            return nn.ReLU()
        elif activation_name == "leaky_relu":
            return nn.LeakyReLU(0.1)
        elif activation_name == "elu":
            return nn.ELU()
        elif activation_name == "silu":
            return nn.SiLU()
        else:
            return nn.ReLU()

    def _build_enhanced_network(self):
        class EnhancedEncoder(nn.Module):
            def __init__(
                self,
                x_dim,
                y_dim,
                latent_dim,
                hidden_dim,
                n_layers,
                dropout,
                use_residual,
                activation,
                use_batch_norm,
            ):
                super(EnhancedEncoder, self).__init__()

                self.use_residual = use_residual

                self.input_layer = nn.Linear(x_dim + y_dim, hidden_dim)

                if use_batch_norm:
                    self.bn1 = nn.BatchNorm1d(hidden_dim)

                self.hidden_layers = nn.ModuleList()
                for i in range(n_layers):
                    if i == 0:
                        continue
                    self.hidden_layers.append(nn.Linear(hidden_dim, hidden_dim))
                    if use_batch_norm:
                        self.hidden_layers.append(nn.BatchNorm1d(hidden_dim))
                    self.hidden_layers.append(activation)
                    if dropout > 0:
                        self.hidden_layers.append(nn.Dropout(dropout))

                self.mean_layer = nn.Linear(hidden_dim, latent_dim)
                self.log_var_layer = nn.Linear(hidden_dim, latent_dim)

                self.apply(self._init_weights)

            def _init_weights(self, m):
                if isinstance(m, nn.Linear):
                    nn.init.xavier_normal_(m.weight, gain=0.5)
                    if m.bias is not None:
                        nn.init.constant_(m.bias, 0)

            def forward(self, x, y):

                inputs = torch.cat([x, y], dim=1)

                h = self.input_layer(inputs)
                if hasattr(self, "bn1"):
                    h = self.bn1(h)
                h = F.leaky_relu(h)

                input_h = h
                for i, layer in enumerate(self.hidden_layers):
                    h = layer(h)

                if self.use_residual:
                    h = h + input_h

                mean = self.mean_layer(h)
                log_var = torch.clamp(self.log_var_layer(h), min=-10.0, max=10.0)

                return mean, log_var

        class EnhancedDecoder(nn.Module):
            def __init__(
                self,
                x_dim,
                latent_dim,
                hidden_dim,
                n_layers,
                dropout,
                use_residual,
                activation,
                use_batch_norm,
            ):
                super(EnhancedDecoder, self).__init__()

                self.use_residual = use_residual

                self.input_layer = nn.Linear(x_dim + latent_dim, hidden_dim)

                if use_batch_norm:
                    self.bn1 = nn.BatchNorm1d(hidden_dim)

                self.hidden_layers = nn.ModuleList()
                for i in range(n_layers):
                    if i == 0:
                        continue
                    self.hidden_layers.append(nn.Linear(hidden_dim, hidden_dim))
                    if use_batch_norm:
                        self.hidden_layers.append(nn.BatchNorm1d(hidden_dim))
                    self.hidden_layers.append(activation)
                    if dropout > 0:
                        self.hidden_layers.append(nn.Dropout(dropout))

                self.output_layer = nn.Linear(hidden_dim, 1)

                self.apply(self._init_weights)

            def _init_weights(self, m):
                if isinstance(m, nn.Linear):
                    nn.init.xavier_normal_(m.weight, gain=0.5)
                    if m.bias is not None:
                        nn.init.constant_(m.bias, 0)

            def forward(self, x, z):

                inputs = torch.cat([x, z], dim=1)

                h = self.input_layer(inputs)
                if hasattr(self, "bn1"):
                    h = self.bn1(h)
                h = F.leaky_relu(h)

                input_h = h
                for i, layer in enumerate(self.hidden_layers):
                    h = layer(h)

                if self.use_residual:
                    h = h + input_h

                return self.output_layer(h)

        self.encoder = EnhancedEncoder(
            self.x_dim,
            self.y_dim,
            self.latent_dim,
            self.hidden_dim,
            self.n_layers,
            self.dropout,
            self.use_residual,
            self.activation,
            self.use_batch_norm,
        ).to(self.device)

        self.decoder = EnhancedDecoder(
            self.x_dim,
            self.latent_dim,
            self.hidden_dim,
            self.n_layers,
            self.dropout,
            self.use_residual,
            self.activation,
            self.use_batch_norm,
        ).to(self.device)

    def _reparameterize(self, mu, log_var):

        log_var = torch.clamp(log_var, min=-10.0, max=10.0)
        std = torch.exp(0.5 * log_var)
        eps = torch.randn_like(std)
        return mu + eps * std

    def _train_enhanced_cvae(self, epochs, batch_size, learning_rate, weight_decay):

        dataset = TensorDataset(self.X_train_tensor, self.Y_train_tensor)
        dataloader = DataLoader(
            dataset, batch_size=batch_size, shuffle=True, num_workers=0
        )

        optimizer = optim.AdamW(
            list(self.encoder.parameters()) + list(self.decoder.parameters()),
            lr=learning_rate,
            weight_decay=weight_decay,
        )

        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=20, min_lr=1e-5
        )

        best_loss = float("inf")
        patience_counter = 0

        beta_start = 0.01
        beta_end = self.beta

        if self.verbose:
            print(f"CVAE training start...")

            pbar = tqdm(total=epochs, desc="CVAE训练进度")

        for epoch in range(epochs):
            epoch_loss = 0
            epoch_recon_loss = 0
            epoch_kl_loss = 0
            num_batches = 0

            if self.beta_anneal:

                beta_t = beta_start + (beta_end - beta_start) * min(
                    1.0, epoch / (epochs / 3)
                )
            else:
                beta_t = self.beta

            for x_batch, y_batch in dataloader:

                mu, log_var = self.encoder(x_batch, y_batch)
                z = self._reparameterize(mu, log_var)
                y_recon = self.decoder(x_batch, z)

                recon_loss = F.mse_loss(y_recon, y_batch)

                kl_loss = (
                    -0.5
                    * torch.sum(
                        1 + log_var - mu.pow(2) - torch.exp(log_var), dim=1
                    ).mean()
                )

                loss = recon_loss + beta_t * kl_loss

                optimizer.zero_grad()
                loss.backward()

                torch.nn.utils.clip_grad_norm_(
                    list(self.encoder.parameters()) + list(self.decoder.parameters()),
                    max_norm=1.0,
                )
                optimizer.step()

                epoch_loss += loss.item()
                epoch_recon_loss += recon_loss.item()
                epoch_kl_loss += kl_loss.item()
                num_batches += 1

            avg_loss = epoch_loss / num_batches
            avg_recon_loss = epoch_recon_loss / num_batches
            avg_kl_loss = epoch_kl_loss / num_batches

            scheduler.step(avg_loss)

            if self.verbose:
                pbar.set_postfix(
                    {
                        "Loss": f"{avg_loss:.6f}",
                        "Recon": f"{avg_recon_loss:.6f}",
                        "KL": f"{avg_kl_loss:.6f}",
                        "Beta": f"{beta_t:.4f}",
                        "LR": f"{optimizer.param_groups[0]['lr']:.6f}",
                    }
                )
                pbar.update(1)

            if epoch >= self.min_epochs:

                if avg_loss < best_loss * 0.995:
                    best_loss = avg_loss
                    patience_counter = 0
                else:
                    patience_counter += 1

                if patience_counter >= self.patience:
                    if self.verbose:
                        pbar.write(f"提前停止在第 {epoch+1} 轮 (最小轮数: {self.min_epochs})")
                    break

        if self.verbose:
            pbar.close()
            print("CVAE训练完成!")

    def generate(self, x, size=100):
        """Generate samples from the fitted conditional distribution."""
        if isinstance(x, (int, float)):
            x = np.array([x])

        if len(x.shape) == 1:
            x = x.reshape(1, -1)

        x_norm = (x - self.X_mean) / self.X_std
        x_tensor = torch.FloatTensor(x_norm).to(self.device)

        x_repeated = x_tensor.repeat(size, 1)

        self.encoder.eval()
        self.decoder.eval()
        with torch.no_grad():

            z = torch.randn(size, self.latent_dim, device=self.device)

            gen_y_norm = self.decoder(x_repeated, z)

        gen_y = gen_y_norm.cpu().numpy() * self.Y_std + self.Y_mean
        return gen_y.flatten()

    def cdf(self, x, y, num_samples=1000):
        """Estimate the conditional cumulative distribution function."""
        if isinstance(x, (int, float)):
            x = np.array([x])

        if len(x.shape) == 1:
            x = x.reshape(1, -1)

        cache_key = tuple(x.flatten())

        if cache_key not in self.sample_cache:
            samples = self.generate(x, size=num_samples)
            self.sample_cache[cache_key] = samples

        samples = self.sample_cache[cache_key]

        if hasattr(y, "__len__") and not isinstance(y, str):
            return np.array([np.mean(samples <= y_val) for y_val in y])
        else:
            return np.mean(samples <= y)


class Diffusion:
    """Conditional diffusion model with stability safeguards."""

    def __init__(
        self,
        X_train,
        Y_train,
        timesteps=100,
        hidden_dim=256,
        epochs=800,
        batch_size=128,
        learning_rate=0.0002,
        n_layers=4,
        dropout=0.1,
        ema_decay=0.999,
        gradient_clip=1.0,
        patience=100,
        min_epochs=300,
        sampling_steps=100,
        verbose=True,
    ):

        self.X_train = np.asarray(X_train, dtype=np.float32)
        self.Y_train = np.asarray(Y_train, dtype=np.float32)

        if len(self.Y_train.shape) == 1:
            self.Y_train = self.Y_train.reshape(-1, 1)

        self.verbose = verbose
        self.patience = patience
        self.min_epochs = min_epochs
        self.ema_decay = ema_decay
        self.gradient_clip = gradient_clip
        self.sampling_steps = sampling_steps
        self.timesteps = timesteps
        self.hidden_dim = hidden_dim

        self.device = get_device()
        if self.verbose:
            print(f"稳定版Diffusion使用设备: {self.device}")

        self.X_mean = np.mean(self.X_train, axis=0, keepdims=True)
        self.X_std = np.std(self.X_train, axis=0, keepdims=True) + 1e-6
        self.Y_mean = np.mean(self.Y_train, axis=0, keepdims=True)
        self.Y_std = np.std(self.Y_train, axis=0, keepdims=True) + 1e-6

        X_norm = np.clip((self.X_train - self.X_mean) / self.X_std, -5, 5)
        Y_norm = np.clip((self.Y_train - self.Y_mean) / self.Y_std, -5, 5)

        self.X_train_tensor = torch.FloatTensor(X_norm).to(self.device)
        self.Y_train_tensor = torch.FloatTensor(Y_norm).to(self.device)

        self.x_dim = self.X_train.shape[1]

        self._setup_stable_diffusion()

        self.model = self._build_stable_network(n_layers, dropout).to(self.device)

        self.ema_model = self._build_stable_network(n_layers, dropout).to(self.device)
        self.ema_model.load_state_dict(self.model.state_dict())

        self._train_stable_diffusion(epochs, batch_size, learning_rate)

        self.sample_cache = {}

    def _setup_stable_diffusion(self):
        def cosine_beta_schedule(timesteps, s=0.008):
            steps = timesteps + 1
            x = torch.linspace(0, timesteps, steps)
            alphas_cumprod = (
                torch.cos(((x / timesteps) + s) / (1 + s) * np.pi * 0.5) ** 2
            )
            alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
            betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
            return torch.clip(betas, 0.0001, 0.02)

        betas = cosine_beta_schedule(self.timesteps)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)

        epsilon = 1e-7
        alphas_cumprod = torch.clamp(alphas_cumprod, min=epsilon, max=1.0 - epsilon)

        self.betas = betas.to(self.device)
        self.alphas = alphas.to(self.device)
        self.alphas_cumprod = alphas_cumprod.to(self.device)
        self.sqrt_alphas_cumprod = torch.sqrt(alphas_cumprod).to(self.device)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - alphas_cumprod).to(
            self.device
        )

        alphas_cumprod_prev = torch.cat([torch.ones(1), alphas_cumprod[:-1]])
        self.posterior_variance = (
            betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod + epsilon)
        )
        self.posterior_mean_coef1 = (
            betas * torch.sqrt(alphas_cumprod_prev) / (1.0 - alphas_cumprod + epsilon)
        )
        self.posterior_mean_coef2 = (
            (1.0 - alphas_cumprod_prev)
            * torch.sqrt(alphas)
            / (1.0 - alphas_cumprod + epsilon)
        )

        self.posterior_variance = self.posterior_variance.to(self.device)
        self.posterior_mean_coef1 = self.posterior_mean_coef1.to(self.device)
        self.posterior_mean_coef2 = self.posterior_mean_coef2.to(self.device)

    def _build_stable_network(self, n_layers, dropout):
        class StableTimeEmbedding(nn.Module):
            def __init__(self, dim, max_period=10000):
                super().__init__()
                self.dim = dim
                self.max_period = max_period

            def forward(self, t):

                t = t.float()
                if len(t.shape) == 0:
                    t = t.unsqueeze(0)
                if len(t.shape) == 1:
                    t = t.unsqueeze(1)

                half_dim = self.dim // 2
                freqs = torch.exp(
                    -math.log(self.max_period)
                    * torch.arange(half_dim, dtype=torch.float32, device=t.device)
                    / half_dim
                )
                args = t * freqs.unsqueeze(0)
                embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)

                if self.dim % 2:
                    embedding = torch.cat(
                        [embedding, torch.zeros_like(embedding[:, :1])], dim=-1
                    )

                return embedding

        class StableResidualBlock(nn.Module):
            def __init__(self, dim, time_emb_dim, dropout):
                super().__init__()

                self.time_mlp = nn.Sequential(
                    nn.SiLU(),
                    nn.Linear(time_emb_dim, dim),
                    nn.Dropout(dropout * 0.5),
                )

                self.block1 = nn.Sequential(
                    nn.GroupNorm(8, dim) if dim >= 8 else nn.LayerNorm(dim),
                    nn.SiLU(),
                    nn.Linear(dim, dim),
                    nn.Dropout(dropout),
                )

                self.block2 = nn.Sequential(
                    nn.GroupNorm(8, dim) if dim >= 8 else nn.LayerNorm(dim),
                    nn.SiLU(),
                    nn.Linear(dim, dim),
                    nn.Dropout(dropout),
                )

                self._init_weights()

            def _init_weights(self):
                for module in [self.time_mlp, self.block1, self.block2]:
                    for m in module.modules():
                        if isinstance(m, nn.Linear):
                            nn.init.xavier_normal_(m.weight, gain=0.5)
                            if m.bias is not None:
                                nn.init.zeros_(m.bias)

            def forward(self, x, time_emb):

                time_out = self.time_mlp(time_emb)

                h = self.block1(x)
                h = h + time_out

                h = self.block2(h)

                return x + h * 0.1

        class StableNoisePredictor(nn.Module):
            def __init__(self, x_dim, hidden_dim, timesteps, n_layers, dropout):
                super().__init__()
                self.timesteps = timesteps
                self.x_dim = x_dim
                self.hidden_dim = hidden_dim

                time_emb_dim = hidden_dim * 2
                self.time_embedding = StableTimeEmbedding(time_emb_dim)

                self.condition_encoder = nn.Sequential(
                    nn.Linear(x_dim, hidden_dim),
                    nn.LayerNorm(hidden_dim),
                    nn.SiLU(),
                    nn.Dropout(dropout * 0.5),
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.LayerNorm(hidden_dim),
                    nn.SiLU(),
                )

                self.y_encoder = nn.Sequential(
                    nn.Linear(1, hidden_dim // 2),
                    nn.SiLU(),
                    nn.Linear(hidden_dim // 2, hidden_dim),
                )

                self.input_proj = nn.Linear(hidden_dim * 2, hidden_dim)

                self.blocks = nn.ModuleList(
                    [
                        StableResidualBlock(hidden_dim, time_emb_dim, dropout)
                        for _ in range(n_layers)
                    ]
                )

                self.out_norm = nn.LayerNorm(hidden_dim)
                self.out_proj = nn.Linear(hidden_dim, 1)

                nn.init.zeros_(self.out_proj.weight)
                nn.init.zeros_(self.out_proj.bias)

            def forward(self, y, x, t):

                if torch.isnan(y).any() or torch.isnan(x).any():
                    if self.training:
                        print("警告：输入包含NaN值")
                    y = torch.nan_to_num(y, nan=0.0)
                    x = torch.nan_to_num(x, nan=0.0)

                t_normalized = t.float() / self.timesteps
                time_emb = self.time_embedding(t_normalized)

                cond_emb = self.condition_encoder(x)

                y_emb = self.y_encoder(y)

                h = torch.cat([cond_emb, y_emb], dim=1)
                h = self.input_proj(h)

                for block in self.blocks:
                    h = block(h, time_emb)

                h = self.out_norm(h)
                output = self.out_proj(h)

                if torch.isnan(output).any():
                    if self.training:
                        print("警告：输出包含NaN值")
                    output = torch.nan_to_num(output, nan=0.0)

                return output

        return StableNoisePredictor(
            self.x_dim, self.hidden_dim, self.timesteps, n_layers, dropout
        )

    def _update_ema_model(self):

        with torch.no_grad():
            for ema_param, model_param in zip(
                self.ema_model.parameters(), self.model.parameters()
            ):

                if torch.isnan(model_param).any():
                    print("警告：模型参数包含NaN值，跳过EMA更新")
                    continue
                ema_param.data.mul_(self.ema_decay).add_(
                    model_param.data, alpha=1 - self.ema_decay
                )

    def _train_stable_diffusion(self, epochs, batch_size, learning_rate):

        dataset = TensorDataset(self.X_train_tensor, self.Y_train_tensor)
        dataloader = DataLoader(
            dataset, batch_size=batch_size, shuffle=True, num_workers=0
        )

        optimizer = optim.AdamW(
            self.model.parameters(),
            lr=learning_rate,
            betas=(0.9, 0.999),
            weight_decay=0.01,
            eps=1e-8,
        )

        warmup_epochs = min(50, epochs // 8)
        scheduler = optim.lr_scheduler.ChainedScheduler(
            [
                optim.lr_scheduler.LinearLR(
                    optimizer, start_factor=0.1, total_iters=warmup_epochs
                ),
                optim.lr_scheduler.CosineAnnealingLR(
                    optimizer, T_max=epochs - warmup_epochs, eta_min=learning_rate / 100
                ),
            ]
        )

        best_loss = float("inf")
        patience_counter = 0
        loss_history = []
        window_size = 20

        loss_variance_threshold = 0.1

        if self.verbose:
            print(f"开始稳定版Diffusion训练")
            print(f"最小训练轮数: {self.min_epochs}, 耐心值: {self.patience}")
            print(f"使用时间步数: {self.timesteps}, 网络维度: {self.hidden_dim}")
            pbar = tqdm(total=epochs, desc="稳定版Diffusion训练")

        for epoch in range(epochs):
            self.model.train()
            epoch_loss = 0.0
            num_batches = 0
            epoch_nan_count = 0

            for x_batch, y_batch in dataloader:

                t = torch.randint(
                    0, self.timesteps, (x_batch.shape[0],), device=self.device
                )

                noise = torch.randn_like(y_batch)

                sqrt_alpha_cumprod = self.sqrt_alphas_cumprod[t].view(-1, 1)
                sqrt_one_minus_alpha_cumprod = self.sqrt_one_minus_alphas_cumprod[
                    t
                ].view(-1, 1)

                noisy_y = (
                    sqrt_alpha_cumprod * y_batch + sqrt_one_minus_alpha_cumprod * noise
                )

                if torch.isnan(noisy_y).any():
                    epoch_nan_count += 1
                    continue

                predicted_noise = self.model(noisy_y, x_batch, t)

                loss = F.smooth_l1_loss(predicted_noise, noise, beta=0.1)

                if torch.isnan(loss).any() or torch.isinf(loss).any():
                    epoch_nan_count += 1
                    continue

                optimizer.zero_grad(set_to_none=True)
                loss.backward()

                grad_norm = torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.gradient_clip
                )

                if grad_norm > 10.0:
                    continue

                optimizer.step()

                if num_batches % 10 == 0:
                    self._update_ema_model()

                epoch_loss += loss.item()
                num_batches += 1

            scheduler.step()

            if num_batches > 0:
                avg_loss = epoch_loss / num_batches
            else:
                avg_loss = float("inf")

            loss_history.append(avg_loss)
            if len(loss_history) > window_size * 2:
                loss_history.pop(0)

            if self.verbose:
                current_lr = (
                    scheduler.get_last_lr()[0]
                    if hasattr(scheduler, "get_last_lr")
                    else learning_rate
                )
                pbar.set_postfix(
                    {
                        "Loss": f"{avg_loss:.6f}",
                        "LR": f"{current_lr:.7f}",
                        "NaN_batches": epoch_nan_count,
                    }
                )
                pbar.update(1)

            if epoch >= self.min_epochs and len(loss_history) >= window_size:

                recent_losses = loss_history[-window_size:]
                avg_recent_loss = sum(recent_losses) / len(recent_losses)

                loss_variance = np.var(recent_losses)

                if loss_variance < loss_variance_threshold:
                    if avg_recent_loss < best_loss * 0.999:
                        best_loss = avg_recent_loss
                        patience_counter = 0

                        best_model_state = {
                            k: v.clone() for k, v in self.model.state_dict().items()
                        }
                    else:
                        patience_counter += 1

                    if patience_counter >= self.patience:
                        if self.verbose:
                            pbar.write(f"在epoch {epoch+1}提前停止训练")

                            if "best_model_state" in locals():
                                self.model.load_state_dict(best_model_state)
                                self.ema_model.load_state_dict(best_model_state)
                        break

        if self.verbose:
            pbar.close()
            print("稳定版Diffusion训练完成!")

    def generate(self, x, size=100):
        """Generate samples from the fitted conditional distribution."""
        if isinstance(x, (int, float)):
            x = np.array([x])

        if len(x.shape) == 1:
            x = x.reshape(1, -1)

        x_norm = np.clip((x - self.X_mean) / self.X_std, -3, 3)
        x_tensor = torch.FloatTensor(x_norm).to(self.device)
        x_repeated = x_tensor.repeat(size, 1)

        y = torch.randn(size, 1, device=self.device) * 0.8

        self.ema_model.eval()
        with torch.no_grad():

            for i in range(self.timesteps - 1, -1, -1):
                t = torch.full((size,), i, device=self.device, dtype=torch.long)

                predicted_noise = self.ema_model(y, x_repeated, t)

                if torch.isnan(predicted_noise).any():
                    predicted_noise = torch.zeros_like(predicted_noise)

                if i > 0:

                    alpha_t = self.alphas_cumprod[i]
                    alpha_t_prev = self.alphas_cumprod[i - 1]

                    pred_x0 = (
                        y - torch.sqrt(1 - alpha_t).view(-1, 1) * predicted_noise
                    ) / torch.sqrt(alpha_t).view(-1, 1)

                    pred_x0 = torch.clamp(pred_x0, -4, 4)

                    pred_mean = (
                        torch.sqrt(alpha_t_prev).view(-1, 1) * pred_x0
                        + torch.sqrt(1 - alpha_t_prev).view(-1, 1) * predicted_noise
                    )

                    if i > 1:
                        posterior_variance = self.posterior_variance[i]
                        noise_scale = torch.sqrt(posterior_variance) * 0.5
                        noise = torch.randn_like(y) * noise_scale.view(-1, 1)
                        y = pred_mean + noise
                    else:
                        y = pred_mean
                else:

                    y = (
                        y - torch.sqrt(1 - alpha_t).view(-1, 1) * predicted_noise
                    ) / torch.sqrt(alpha_t).view(-1, 1)

                y = torch.clamp(y, -5, 5)

        y_denorm = y.cpu().numpy() * self.Y_std + self.Y_mean

        y_denorm = np.nan_to_num(y_denorm, nan=0.0, posinf=1e6, neginf=-1e6)

        return y_denorm.flatten()

    def cdf(self, x, y, num_samples=2000):
        """Estimate the conditional cumulative distribution function."""
        if isinstance(x, (int, float)):
            x = np.array([x])

        if len(x.shape) == 1:
            x = x.reshape(1, -1)

        cache_key = tuple(x.flatten())

        if cache_key not in self.sample_cache:
            samples = self.generate(x, size=num_samples)
            self.sample_cache[cache_key] = samples

        samples = self.sample_cache[cache_key]

        if hasattr(y, "__len__") and not isinstance(y, str):
            return np.array([np.mean(samples <= y_val) for y_val in y])
        else:
            return np.mean(samples <= y)
