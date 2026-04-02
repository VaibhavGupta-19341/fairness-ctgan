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

where L_fair = |P(ŷ=1|s=0) - P(ŷ=1|s=1)| computed on each generated batch.

This module subclasses the CTGAN class from the `ctgan` library and overrides
the `fit` method to inject the fairness term into the generator's training loop.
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
    """Fairness-regularized CTGAN.

    Extends the standard CTGAN by adding a demographic parity penalty to the
    generator loss during training. The penalty encourages the generator to
    produce synthetic data where the positive outcome rate is similar across
    values of a protected attribute.

    Args:
        lambda_fair (float):
            Weight of the fairness penalty in the generator loss.
            λ=0 recovers standard CTGAN. Higher values prioritize fairness
            over fidelity. Default: 1.0.
        protected_col (str):
            Name of the binary protected attribute column (e.g., 'sex').
        target_col (str):
            Name of the binary target column (e.g., 'income').
        **kwargs:
            All other arguments are passed to the CTGAN constructor
            (epochs, batch_size, embedding_dim, generator_dim, etc.).
    """

    def __init__(self, lambda_fair=1.0, protected_col='sex', target_col='income', **kwargs):
        super().__init__(**kwargs)
        self.lambda_fair = lambda_fair
        self.protected_col = protected_col
        self.target_col = target_col

        # These will be set during fit() after the DataTransformer processes the data
        self._protected_col_info = None
        self._target_col_info = None

    def _locate_column_in_transformed(self, column_name):
        """Find the start index and span info for a column in the transformed tensor.

        After DataTransformer.transform(), the original columns are mapped to
        contiguous blocks in the output tensor. This method finds where a
        specific column's block starts and its span info (dim, activation_fn).

        Returns:
            tuple: (start_index, span_info_list, column_type) for the column
        """
        st = 0
        for col_info, transform_info in zip(
            self._transformer.output_info_list,
            self._transformer._column_transform_info_list
        ):
            if transform_info.column_name == column_name:
                return st, col_info, transform_info.column_type
            for span_info in col_info:
                st += span_info.dim
        raise ValueError(f"Column '{column_name}' not found in transformed data.")

    def _extract_column_probs(self, fakeact, col_name):
        """Extract the probability/value for a binary column from activated fake data.

        For a binary column encoded via DataTransformer:
        - If continuous (tanh): the normalized value is squashed through sigmoid
          to produce a soft [0,1] probability.
        - If discrete (softmax): returns the probability of the positive class.

        Args:
            fakeact (torch.Tensor): Activated generator output.
            col_name (str): Column name to extract.

        Returns:
            torch.Tensor: Per-sample probability/value for the positive class.
        """
        st, column_info, col_type = self._locate_column_in_transformed(col_name)

        if col_type == 'continuous':
            # Continuous column with mode-specific normalization:
            # First dim = tanh-normalized value, remaining dims = mode one-hot
            # The normalized value is in [-1, 1] from tanh. We use sigmoid
            # to convert it to a soft probability in [0, 1].
            val = fakeact[:, st]
            return torch.sigmoid(val * 3)  # scale factor for sharper sigmoid

        elif col_type == 'discrete':
            # Discrete column with softmax activation
            span_info = column_info[0]  # discrete columns have a single span
            ed = st + span_info.dim
            if span_info.dim == 2:
                return fakeact[:, st + 1]  # P(class=1)
            else:
                return 1.0 - fakeact[:, st]

        raise ValueError(f"Unknown column type '{col_type}' for column '{col_name}'.")

    def _compute_fairness_loss(self, fakeact):
        """Compute the demographic parity penalty on a generated batch.

        L_fair = |E[target | protected=0] - E[target | protected=1]|

        We use soft probabilities from the generator's activated output
        rather than hard predictions, so the loss is differentiable.

        Args:
            fakeact (torch.Tensor): Activated generator output (batch).

        Returns:
            torch.Tensor: Scalar fairness loss (differentiable).
        """
        # Get soft predictions for protected attribute and target
        s_prob = self._extract_column_probs(fakeact, self.protected_col)
        y_prob = self._extract_column_probs(fakeact, self.target_col)

        # Soft demographic parity:
        # E[y | s=0] ≈ sum(y_prob * (1 - s_prob)) / sum(1 - s_prob)
        # E[y | s=1] ≈ sum(y_prob * s_prob) / sum(s_prob)
        # This is differentiable because we use soft group membership.

        eps = 1e-8  # numerical stability

        weight_s0 = 1.0 - s_prob  # "probability of being in group 0"
        weight_s1 = s_prob         # "probability of being in group 1"

        rate_s0 = (y_prob * weight_s0).sum() / (weight_s0.sum() + eps)
        rate_s1 = (y_prob * weight_s1).sum() / (weight_s1.sum() + eps)

        # Absolute difference = Statistical Parity Difference (soft version)
        fairness_loss = torch.abs(rate_s0 - rate_s1)

        return fairness_loss

    @random_state
    def fit(self, train_data, discrete_columns=(), epochs=None):
        """Fit the Fair-CTGAN model to the training data.

        This is a modified version of CTGAN.fit() that adds the fairness
        regularization term to the generator loss. The training loop is
        copied from the parent class with the fairness penalty injected
        at the generator update step.

        Args:
            train_data (pd.DataFrame or np.ndarray): Training data.
            discrete_columns (list): List of discrete column names.
            epochs (int, optional): Override for number of epochs.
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

        # --- Data transformation (same as standard CTGAN) ---
        self._transformer = DataTransformer()
        self._transformer.fit(train_data, discrete_columns)
        train_data = self._transformer.transform(train_data)

        self._data_sampler = DataSampler(
            train_data, self._transformer.output_info_list, self._log_frequency
        )

        data_dim = self._transformer.output_dimensions

        # --- Build networks (same as standard CTGAN) ---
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

        # Extended loss tracking: includes fairness loss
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
                # ============================================================
                # DISCRIMINATOR UPDATE (identical to standard CTGAN)
                # ============================================================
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

                # ============================================================
                # GENERATOR UPDATE (with fairness regularization)
                # ============================================================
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

                # === CORE MODIFICATION: Fairness penalty ===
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

            # --- Logging ---
            generator_loss = loss_g.detach().cpu().item()
            discriminator_loss = loss_d.detach().cpu().item()
            fair_loss_val = fairness_loss.detach().cpu().item() if torch.is_tensor(fairness_loss) else 0.0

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

    def get_training_summary(self):
        """Return a summary of the training process.

        Returns:
            dict: Summary statistics including final losses and lambda value.
        """
        if self.loss_values is None or self.loss_values.empty:
            return {"status": "not trained"}

        last = self.loss_values.iloc[-1]
        return {
            "lambda_fair": self.lambda_fair,
            "epochs": len(self.loss_values),
            "final_generator_loss": last["Generator Loss"],
            "final_discriminator_loss": last["Discriminator Loss"],
            "final_fairness_loss": last["Fairness Loss"],
            "protected_col": self.protected_col,
            "target_col": self.target_col,
        }
