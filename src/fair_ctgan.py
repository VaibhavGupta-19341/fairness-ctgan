"""
Fair-CTGAN: Fairness-Regularized Conditional Tabular GAN
=========================================================
IDAI-780 Capstone | Checkpoint 3
Author: Vaibhav Gupta (vg4614@rit.edu)
Advisor: Dr. Zhiqiang Tao

Core contribution: Modify CTGAN's generator loss to include a demographic
parity penalty, encouraging the generator to produce synthetic data where
positive outcome rates are similar across protected groups.

    L_G = L_WGAN + L_cond + λ · L_fair

Three variants of L_fair are implemented, each addressing a specific
limitation of the previous approach:

    V1 (soft_proxy): Fully differentiable soft sigmoid approximation.
        Estimates group membership and outcome rates from normalized values.

    V2 (hard_groups): Hard group assignment with soft target values.
        Uses straight-through estimator for group membership.

    V3 (decode_scale): Decode-and-scale approach.
        Decodes the batch to get actual values, uses real SPD to scale
        a differentiable proxy loss.

All three variants converge during training but fail to transfer fairness
improvements to downstream classifiers, due to the non-linear mapping
introduced by the DataTransformer's Bayesian GMM normalization.

This module subclasses the CTGAN class from the `ctgan` library.
"""

import warnings
import numpy as np
import pandas as pd
import torch
from torch import optim
from torch.nn import functional
from tqdm import tqdm

from ctgan.data_sampler import DataSampler
from ctgan.data_transformer import DataTransformer
from ctgan.synthesizers._utils import _format_score, validate_and_set_device
from ctgan.synthesizers.ctgan import CTGAN, Generator, Discriminator
from ctgan.synthesizers.base import random_state


class FairCTGAN(CTGAN):
    """Fairness-regularized CTGAN with selectable fairness penalty variant.

    Extends the standard CTGAN by adding a demographic parity penalty to the
    generator loss during training.

    Args:
        lambda_fair (float):
            Weight of the fairness penalty. λ=0 recovers standard CTGAN.
            Default: 1.0.
        protected_col (str):
            Name of the binary protected attribute column (e.g., 'sex').
        target_col (str):
            Name of the binary target column (e.g., 'income').
        variant (str):
            Fairness loss variant: 'v1' (soft_proxy), 'v2' (hard_groups),
            or 'v3' (decode_scale). Default: 'v3'.
        **kwargs:
            All other arguments passed to the CTGAN constructor.
    """

    VARIANTS = ('v1', 'v2', 'v3')

    def __init__(self, lambda_fair=1.0, protected_col='sex', target_col='income',
                 variant='v3', **kwargs):
        super().__init__(**kwargs)
        if variant not in self.VARIANTS:
            raise ValueError(f"variant must be one of {self.VARIANTS}, got '{variant}'")
        self.lambda_fair = lambda_fair
        self.protected_col = protected_col
        self.target_col = target_col
        self.variant = variant

    # ------------------------------------------------------------------
    # Column location helpers
    # ------------------------------------------------------------------

    def _get_column_slice(self, col_name):
        """Get start index, dimensions, column type, and output info for a column."""
        st = 0
        for col_info, transform_info in zip(
            self._transformer.output_info_list,
            self._transformer._column_transform_info_list
        ):
            if transform_info.column_name == col_name:
                return st, transform_info.output_dimensions, transform_info.column_type, col_info
            for span_info in col_info:
                st += span_info.dim
        raise ValueError(f"Column '{col_name}' not found in transformed data.")

    def _decode_column(self, fakeact_np, col_name):
        """Decode a single column from activated fake data (numpy) to original values."""
        st, dim, col_type, _ = self._get_column_slice(col_name)
        column_data = fakeact_np[:, st:st + dim]

        for transform_info in self._transformer._column_transform_info_list:
            if transform_info.column_name == col_name:
                if col_type == 'continuous':
                    recovered = self._transformer._inverse_transform_continuous(
                        transform_info, column_data, sigmas=None, st=0
                    )
                    return recovered[col_name].values
                else:
                    recovered = self._transformer._inverse_transform_discrete(
                        transform_info, column_data
                    )
                    return recovered.values
        raise ValueError(f"Column '{col_name}' not found.")

    # ------------------------------------------------------------------
    # Fairness loss: V1 — Soft sigmoid proxy
    # ------------------------------------------------------------------

    def _fairness_loss_v1(self, fakeact):
        """Fully differentiable soft approximation.

        Uses sigmoid to convert normalized values to soft probabilities,
        then computes soft demographic parity.

        Limitation: sigmoid(normalized_value) does not correspond to the
        actual decoded 0/1 because the GMM normalization is non-linear.
        """
        st_s, _, _, _ = self._get_column_slice(self.protected_col)
        st_y, _, _, _ = self._get_column_slice(self.target_col)

        s_prob = torch.sigmoid(fakeact[:, st_s] * 3)
        y_prob = torch.sigmoid(fakeact[:, st_y] * 3)

        eps = 1e-8
        weight_s0 = 1.0 - s_prob
        weight_s1 = s_prob

        rate_s0 = (y_prob * weight_s0).sum() / (weight_s0.sum() + eps)
        rate_s1 = (y_prob * weight_s1).sum() / (weight_s1.sum() + eps)

        return torch.abs(rate_s0 - rate_s1)

    # ------------------------------------------------------------------
    # Fairness loss: V2 — Hard group assignment, soft targets
    # ------------------------------------------------------------------

    def _fairness_loss_v2(self, fakeact):
        """Hard group assignment with straight-through estimator.

        Uses hard thresholding (val > 0) for group membership, soft values
        for target. Gradients flow through the target term only.

        Limitation: the threshold val > 0 does not reliably correspond to
        the decoded group label because GMM modes can be placed anywhere.
        """
        st_s, _, _, _ = self._get_column_slice(self.protected_col)
        st_y, _, _, _ = self._get_column_slice(self.target_col)

        s_val = fakeact[:, st_s]
        y_soft = torch.sigmoid(fakeact[:, st_y] * 5)

        eps = 1e-8
        mask_s0 = (s_val <= 0).float().detach()
        mask_s1 = (s_val > 0).float().detach()

        n_s0 = mask_s0.sum() + eps
        n_s1 = mask_s1.sum() + eps

        rate_s0 = (y_soft * mask_s0).sum() / n_s0
        rate_s1 = (y_soft * mask_s1).sum() / n_s1

        return (rate_s0 - rate_s1) ** 2

    # ------------------------------------------------------------------
    # Fairness loss: V3 — Decode-and-scale
    # ------------------------------------------------------------------

    def _fairness_loss_v3(self, fakeact):
        """Decode the batch, measure real SPD, use as scaling for proxy loss.

        Limitation: even with correct measurement, the gradient from the proxy
        must survive the non-linear inverse transformation.
        """
        fakeact_np = fakeact.detach().cpu().numpy()

        decoded_sex = self._decode_column(fakeact_np, self.protected_col)
        decoded_income = self._decode_column(fakeact_np, self.target_col)

        sex_binary = (decoded_sex > 0.5).astype(float)
        income_binary = (decoded_income > 0.5).astype(float)

        eps = 1e-8
        mask_female = sex_binary < 0.5
        mask_male = sex_binary >= 0.5

        n_female = mask_female.sum() + eps
        n_male = mask_male.sum() + eps

        rate_female = income_binary[mask_female].sum() / n_female
        rate_male = income_binary[mask_male].sum() / n_male
        actual_spd = float(rate_male - rate_female)

        st_income, _, _, _ = self._get_column_slice(self.target_col)
        income_val = fakeact[:, st_income]

        sex_mask_female = torch.from_numpy(mask_female.astype('float32')).to(fakeact.device)
        sex_mask_male = torch.from_numpy(mask_male.astype('float32')).to(fakeact.device)

        mean_income_female = (income_val * sex_mask_female).sum() / (sex_mask_female.sum() + eps)
        mean_income_male = (income_val * sex_mask_male).sum() / (sex_mask_male.sum() + eps)

        proxy_gap = (mean_income_male - mean_income_female)
        scale = abs(actual_spd)

        return scale * proxy_gap ** 2

    # ------------------------------------------------------------------
    # Dispatch
    # ------------------------------------------------------------------

    def _compute_fairness_loss(self, fakeact):
        """Compute fairness loss using the selected variant."""
        if self.variant == 'v1':
            return self._fairness_loss_v1(fakeact)
        elif self.variant == 'v2':
            return self._fairness_loss_v2(fakeact)
        elif self.variant == 'v3':
            return self._fairness_loss_v3(fakeact)
        raise ValueError(f"Unknown variant: {self.variant}")

    # ------------------------------------------------------------------
    # Training loop (modified from CTGAN.fit)
    # ------------------------------------------------------------------

    @random_state
    def fit(self, train_data, discrete_columns=(), epochs=None):
        """Fit the Fair-CTGAN model to the training data.

        Modified CTGAN.fit() with fairness penalty injected at the
        generator update step. Tracks generator, discriminator, and
        fairness losses per epoch.
        """
        self._validate_discrete_columns(train_data, discrete_columns)
        self._validate_null_data(train_data, discrete_columns)

        if epochs is None:
            epochs = self._epochs
        else:
            warnings.warn(
                '`epochs` argument in `fit` method has been deprecated and will be removed '
                'in a future version. Please pass `epochs` to the constructor instead',
                DeprecationWarning,
            )

        self._transformer = DataTransformer()
        self._transformer.fit(train_data, discrete_columns)
        train_data = self._transformer.transform(train_data)

        self._data_sampler = DataSampler(
            train_data, self._transformer.output_info_list, self._log_frequency
        )

        data_dim = self._transformer.output_dimensions

        self._generator = Generator(
            self._embedding_dim + self._data_sampler.dim_cond_vec(),
            self._generator_dim, data_dim
        ).to(self._device)

        discriminator = Discriminator(
            data_dim + self._data_sampler.dim_cond_vec(),
            self._discriminator_dim, pac=self.pac
        ).to(self._device)

        optimizerG = optim.Adam(
            self._generator.parameters(),
            lr=self._generator_lr, betas=(0.5, 0.9),
            weight_decay=self._generator_decay,
        )
        optimizerD = optim.Adam(
            discriminator.parameters(),
            lr=self._discriminator_lr, betas=(0.5, 0.9),
            weight_decay=self._discriminator_decay,
        )

        mean = torch.zeros(self._batch_size, self._embedding_dim, device=self._device)
        std = mean + 1

        self.loss_values = pd.DataFrame(
            columns=['Epoch', 'Generator Loss', 'Discriminator Loss', 'Fairness Loss']
        )

        epoch_iterator = tqdm(range(epochs), disable=(not self._verbose))
        if self._verbose:
            description = 'Gen. ({gen}) | Discrim. ({dis}) | Fair. ({fair})'
            epoch_iterator.set_description(
                description.format(
                    gen=_format_score(0), dis=_format_score(0), fair=_format_score(0)
                )
            )

        steps_per_epoch = max(len(train_data) // self._batch_size, 1)

        for i in epoch_iterator:
            for id_ in range(steps_per_epoch):
                # ---- Discriminator update (identical to standard CTGAN) ----
                for n in range(self._discriminator_steps):
                    fakez = torch.normal(mean=mean, std=std)
                    condvec = self._data_sampler.sample_condvec(self._batch_size)

                    if condvec is None:
                        c1, m1, col, opt = None, None, None, None
                        real = self._data_sampler.sample_data(
                            train_data, self._batch_size, col, opt
                        )
                    else:
                        c1, m1, col, opt = condvec
                        c1 = torch.from_numpy(c1).to(self._device)
                        m1 = torch.from_numpy(m1).to(self._device)
                        fakez = torch.cat([fakez, c1], dim=1)
                        perm = np.arange(self._batch_size)
                        np.random.shuffle(perm)
                        real = self._data_sampler.sample_data(
                            train_data, self._batch_size, col[perm], opt[perm]
                        )
                        c2 = c1[perm]

                    fake = self._generator(fakez)
                    fakeact = self._apply_activate(fake)
                    real = torch.from_numpy(real.astype('float32')).to(self._device)

                    if c1 is not None:
                        fake_cat = torch.cat([fakeact, c1], dim=1)
                        real_cat = torch.cat([real, c2], dim=1)
                    else:
                        real_cat = real
                        fake_cat = fakeact

                    y_fake = discriminator(fake_cat)
                    y_real = discriminator(real_cat)
                    pen = discriminator.calc_gradient_penalty(
                        real_cat, fake_cat, self._device, self.pac
                    )
                    loss_d = -(torch.mean(y_real) - torch.mean(y_fake))

                    optimizerD.zero_grad(set_to_none=False)
                    pen.backward(retain_graph=True)
                    loss_d.backward()
                    optimizerD.step()

                # ---- Generator update (with fairness regularization) ----
                fakez = torch.normal(mean=mean, std=std)
                condvec = self._data_sampler.sample_condvec(self._batch_size)

                if condvec is None:
                    c1, m1, col, opt = None, None, None, None
                else:
                    c1, m1, col, opt = condvec
                    c1 = torch.from_numpy(c1).to(self._device)
                    m1 = torch.from_numpy(m1).to(self._device)
                    fakez = torch.cat([fakez, c1], dim=1)

                fake = self._generator(fakez)
                fakeact = self._apply_activate(fake)

                if c1 is not None:
                    y_fake = discriminator(torch.cat([fakeact, c1], dim=1))
                else:
                    y_fake = discriminator(fakeact)

                if condvec is None:
                    cross_entropy = 0
                else:
                    cross_entropy = self._cond_loss(fake, c1, m1)

                # === CORE MODIFICATION: L_G = L_WGAN + L_cond + λ · L_fair ===
                loss_wgan = -torch.mean(y_fake) + cross_entropy

                if self.lambda_fair > 0:
                    fairness_loss = self._compute_fairness_loss(fakeact)
                    loss_g = loss_wgan + self.lambda_fair * fairness_loss
                else:
                    fairness_loss = torch.tensor(0.0)
                    loss_g = loss_wgan

                optimizerG.zero_grad(set_to_none=False)
                loss_g.backward()
                optimizerG.step()

            # ---- Per-epoch logging ----
            generator_loss = loss_g.detach().cpu().item()
            discriminator_loss = loss_d.detach().cpu().item()
            fair_loss_val = (fairness_loss.detach().cpu().item()
                            if torch.is_tensor(fairness_loss) else 0.0)

            epoch_loss_df = pd.DataFrame({
                'Epoch': [i],
                'Generator Loss': [generator_loss],
                'Discriminator Loss': [discriminator_loss],
                'Fairness Loss': [fair_loss_val],
            })

            if not self.loss_values.empty:
                self.loss_values = pd.concat(
                    [self.loss_values, epoch_loss_df]
                ).reset_index(drop=True)
            else:
                self.loss_values = epoch_loss_df

            if self._verbose:
                epoch_iterator.set_description(
                    description.format(
                        gen=_format_score(generator_loss),
                        dis=_format_score(discriminator_loss),
                        fair=f'{fair_loss_val:.4f}',
                    )
                )

    def save_loss_csv(self, path):
        """Save the training loss history to a CSV file."""
        if self.loss_values is not None and not self.loss_values.empty:
            self.loss_values.to_csv(path, index=False)

    def get_training_summary(self):
        """Return a summary dict of the training process."""
        if self.loss_values is None or self.loss_values.empty:
            return {"status": "not trained"}

        last = self.loss_values.iloc[-1]
        return {
            "variant": self.variant,
            "lambda_fair": self.lambda_fair,
            "epochs": len(self.loss_values),
            "final_generator_loss": last["Generator Loss"],
            "final_discriminator_loss": last["Discriminator Loss"],
            "final_fairness_loss": last["Fairness Loss"],
            "protected_col": self.protected_col,
            "target_col": self.target_col,
        }
