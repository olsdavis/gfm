"""
General generative module base classes.
"""

from abc import ABC, abstractmethod
import os
from typing import Any, Callable

from torchmetrics import MeanMetric
from wandb import Image

from lightning import LightningModule
import torch
from torch import Tensor, nn
from torchvision.utils import make_grid
from torchdiffeq import odeint

import geopandas
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
from shapely.geometry import Point

from gfm.manifold.manifold import Manifold, ManifoldType, manifold_from_name
from gfm.data.components.util import cartesian_from_latlon, lonlat_from_cartesian


def div_fn(u):
    """Accepts a function u:R^D -> R^D."""
    J = torch.func.jacrev(u)

    def ret(x):
        return torch.trace(J(x).squeeze())

    return ret


def output_and_div(vecfield, x, v=None, div_mode="exact"):
    if div_mode == "exact":
        dx = vecfield(x)
        div = torch.vmap(div_fn(vecfield))(x)
    else:
        dx, vjpfunc = torch.func.vjp(vecfield, x)
        vJ = vjpfunc(v)[0]
        div = torch.sum(vJ * v, dim=-1)
    return dx, div


class _ManifoldProjected(nn.Module):
    """
    A wrapper for a neural network that projects its output to the tangent space of a manifold.

    :param net: the neural network to wrap.
    :param manifold: the manifold to project to.
    :param metric_normalize: whether to apply metric normalization to the vector field.
    """

    def __init__(self, net: nn.Module, manifold: Manifold, metric_normalize: bool):
        super().__init__()
        self.net = net
        self.manifold = manifold
        self.metric_normalize = metric_normalize

    def forward(self, x: Tensor, r: Tensor, t: Tensor) -> Tensor:
        # a bit ugly, but useful for SO3
        if x.ndim == 3 and self.manifold.get_type() == ManifoldType.SO3:
            out = self.net(x.reshape(-1, 9), r, t)
        else:
            out = self.net(x, r, t)

        if self.manifold.get_type() == ManifoldType.SO3:
            out = self.manifold.project_tangent(x.reshape(-1, 3, 3), out.reshape(-1, 3, 3))
        else:
            out = self.manifold.project_tangent(x, out)
        if self.metric_normalize:
            out = self.manifold.metric_normalize(x, out)
        return out.reshape_as(x)


class GenerativeModule(LightningModule, ABC):
    def __init__(
        self,
        net: nn.Module,
        in_shape: tuple[int, ...],
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler.LRScheduler,
        compile: bool,
        atol: float = 1e-5,
        rtol: float = 1e-5,
        div_mode: str = "exact",
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        torch.set_float32_matmul_precision("high")
        self.save_hyperparameters(logger=False, ignore=["teacher"])
        self.net = net
        self._val_nll_metric = MeanMetric() if self.val_nll else None
        self._test_nll_metric = MeanMetric() if self.val_nll else None

        self.train_loss = MeanMetric()
        self.val_loss = MeanMetric()
        self.test_loss = MeanMetric()

    def get_instantaneous_vf(self, t: Tensor) -> Callable[[Tensor], Tensor]:
        """
        Returns a callable that computes the instantaneous vector field at time `t`.

        :param t: time tensor of shape (B,).
        :return: the instantaneous vector field at time `t`.
        """
        return lambda x: self.net(x, t, t)

    def get_stage(self) -> str:
        """
        Returns whether the trainer is in train/val/test.
        """
        if self.trainer.state.stage == "train":
            return "train"
        elif self.trainer.state.stage == "validate":
            return "val"
        elif self.trainer.state.stage in ["test", "predict"]:
            return "test"
        return "misc"

    @abstractmethod
    def name(self) -> str:
        """
        Returns the name of the method.
        """

    @abstractmethod
    def get_loss(self, x: Tensor | list[Tensor] | dict[str, Tensor]) -> Tensor | None:
        """
        Computes the loss.
        """

    @property
    def is_sampling_time_zero_to_one(self) -> bool:
        """
        Returns `True` iff the sampling process starts at time zero, and ends at time one.
        """
        return True

    @property
    def val_nll(self) -> bool:
        """
        True if negative log likelihood should be evaluated at the end of each epoch
        on each validation batch, and on each test batch.
        """
        return False

    @property
    def val_images(self) -> bool:
        """
        True if images should be sampled at the end of each epoch.
        """
        return False

    @abstractmethod
    def sample_batch(self, steps: int, sz: int) -> Tensor:
        """
        Samples a batch of size `sz` in `steps` steps.

        :param steps: number of steps to sample with.
        :param sz: number of samples to generate.
        """

    @abstractmethod
    def log_prob_prior(self, x: Tensor) -> Tensor:
        """
        Computes the log probability of the prior distribution at the given points.
        """

    def sample(
        self, steps: int, sz: int, batch_size: int | None = None
    ) -> list[Tensor]:
        """
        Samples a batch of size `sz` in `steps` steps.

        :param steps: number of steps to sample with.
        :param sz: total number of samples to generate.
        :param batch_size: batch size for sampling. If None, uses the training batch size.
        :return: list of tensors of samples.
        """
        to_sample = sz
        batch_size = batch_size or self.trainer.datamodule.hparams.batch_size
        ret = []
        while to_sample > 0:
            samples = self.sample_batch(steps=steps, sz=min(batch_size, to_sample))
            to_sample -= samples.shape[0]
            ret += [samples]
        return ret

    @torch.inference_mode(False)  # to use torch.func
    @torch.no_grad()
    def evaluate_nll(self, x0: Tensor) -> Tensor:
        """
        Evaluates the negative log likelihood of the model on the input data `x`.

        From: https://github.com/facebookresearch/riemannian-fm.
        """
        v = None
        if self.hparams.div_mode == "rademacher":
            v = torch.randint(low=0, high=2, size=x0.shape).to(x0) * 2 - 1

        def odefunc(t, tensor):
            t = t.to(tensor)
            x = tensor[..., : self.hparams.in_shape[-1]]
            vecfield = self.get_instantaneous_vf(t)
            dx, div = output_and_div(vecfield, x, v=v, div_mode=self.hparams.div_mode)

            """
            if hasattr(self.manifold, "logdetG"):

                def _jvp(x, v):
                    return torch.func.jvp(self.manifold.logdetG, (x,), (v,))[1]

                corr = torch.vmap(_jvp)(x, dx)
                div = div + 0.5 * corr.to(div)
            """

            div = div.reshape(-1, 1)
            del t, x
            return torch.cat([dx, div], dim=-1)

        # TODO: only for SO(3), might need fix
        if x0.ndim > 2:
            x0 = x0.reshape(x0.shape[0], -1)
        state0 = torch.cat([x0, torch.zeros_like(x0[..., :1])], dim=-1)
        if self.is_sampling_time_zero_to_one:
            timesteps = torch.linspace(1.0, 0.0, 2)
        else:
            timesteps = torch.linspace(0.0, 1.0, 2)
        try:
            state1 = odeint(
                odefunc,
                state0,
                t=timesteps.to(x0),
                atol=self.hparams.atol,
                rtol=self.hparams.rtol,
                method="dopri5",
                options={"min_step": 1e-5},
            )[-1]
            x1, logdetjac = state1[..., : self.hparams.in_shape[-1]], state1[..., -1]
            if hasattr(self, "manifold"):
                x1 = self.manifold.project(x1)
            logp1 = self.log_prob_prior(x1)
            ll = logp1 + logdetjac
            return -ll
        except Exception as e:
            print(f"Encountered error during NLL eval: {e}")
            return torch.full((x0.shape[0],), torch.inf).to(x0)

    def training_step(self, batch: Tensor | dict[str, Tensor], batch_idx: int):
        loss = self.get_loss(batch)
        self.train_loss(loss or torch.inf)
        self.log(
            "train/loss", self.train_loss, on_step=False, on_epoch=True, prog_bar=True
        )
        return loss

    def validation_step(self, batch: Tensor | dict[str, Tensor], batch_idx: int):
        loss = self.get_loss(batch)
        if loss is not None:
            self.val_loss(loss)
        self.log("val/loss", self.val_loss, on_step=False, on_epoch=True, prog_bar=True)
        if self.val_nll:
            if isinstance(batch, dict):
                nll = self.evaluate_nll(batch["x1"])
            else:
                nll = self.evaluate_nll(batch)
            self._val_nll_metric(nll)
            self.log(
                "val/nll",
                self._val_nll_metric,
                on_step=False,
                on_epoch=True,
                prog_bar=True,
            )

    def test_step(self, batch: Tensor | dict[str, Tensor], batch_idx: int):
        loss = self.get_loss(batch)
        self.test_loss(loss or torch.inf)
        self.log(
            "test/loss", self.test_loss, on_step=False, on_epoch=True, prog_bar=True
        )
        if self.val_nll:
            nll = self.evaluate_nll(batch)
            self._test_nll_metric(nll)
            self.log(
                "test/nll",
                self._test_nll_metric,
                on_step=False,
                on_epoch=True,
                prog_bar=True,
            )

    def on_validation_epoch_end(self) -> None:
        if self.val_images:
            batch = self.sample_batch(steps=1, sz=64)
            # make grid of samples torchvision
            grid = make_grid(
                batch,
                nrow=8,
                normalize=True,
                value_range=self.trainer.datamodule.value_range,
            )
            img = Image(grid)
            self.logger.experiment.log(
                {
                    "val/samples": img,
                    "global_step": self.current_epoch,
                }
            )

    def setup(self, stage: str):
        if self.hparams.compile and stage == "fit":
            self.net = torch.compile(self.net)

    def configure_optimizers(self) -> dict[str, Any]:
        optimizer = self.hparams.optimizer(params=self.trainer.model.parameters())
        if self.hparams.scheduler is not None:
            scheduler = self.hparams.scheduler(optimizer=optimizer)
            return {
                "optimizer": optimizer,
                "lr_scheduler": {
                    "scheduler": scheduler,
                    "monitor": "val/loss",
                    "interval": "epoch",
                    "frequency": 1,
                },
            }
        return {"optimizer": optimizer}


class RiemannianGenerativeModule(GenerativeModule):
    """
    Generative module for Riemannian geometry.

    :param evaluate_mmd (list[int] | None): None if the MMD should not be evaluated. If
        not none, then the MMD for the specified steps will be evaluated.
    :param tori_plot (bool): whether to plot torus plots at the end of testing.
    :param earth_plot (bool): whether to plot earth plots at the end of testing.
    :param skip_proj (bool): whether to skip projection to the manifold tangent space.
    :param metric_normalize (bool): whether to apply metric normalization to the vector field.
    """

    def __init__(
        self,
        manifold: str = "euclidean",
        evaluate_mmd: list[int] | None = [1, 2, 8, 16, 32, 64, 100],
        tori_plot: bool = False,
        earth_plot: bool = False,
        skip_proj: bool = False,
        metric_normalize: bool = False,
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.manifold = manifold_from_name(manifold)
        self.net = _ManifoldProjected(self.net, self.manifold, metric_normalize) if not skip_proj else self.net

    def log_prob_prior(self, x: Tensor) -> Tensor:
        return self.manifold.logp0(x)

    @torch.inference_mode()
    def _compute_mmd(self, x: Tensor, y: Tensor, gamma: float = 1.0) -> float:
        assert x.shape[0] == y.shape[0]

        def _kernel(a: Tensor, b: Tensor) -> Tensor:
            ds = self.manifold.distance(a, b).square_()
            ds = (-gamma * ds).exp()
            return ds

        # calculate inner x, inner y, cross x and y
        x0 = x.repeat((x.shape[0],) + (1,) * (x.ndim - 1))
        x1 = x.repeat_interleave(x.shape[0], dim=0)
        y0 = y.repeat((y.shape[0],) + (1,) * (y.ndim - 1))
        y1 = y.repeat_interleave(y.shape[0], dim=0)
        inner_x = _kernel(x0, x1)
        inner_y = _kernel(y0, y1)
        cross_xy = _kernel(x0, y1)
        return (inner_x + inner_y - 2 * cross_xy).mean().sqrt().item()

    def _evaluate_mmd(self, stage: str) -> None:
        assert stage in ["val", "test"], "can only be in val/train for MMD evaluation"
        if not hasattr(self.trainer.datamodule, f"get_{stage}_tensor"):
            print(
                f"No get_{stage}_tensor defined on datamodule, {type(self.trainer.datamodule).__name__}, skipping MMD evaluation"
            )
            return
        # access validation set
        try:
            val_set: Tensor = getattr(
                self.trainer.datamodule, f"get_{stage}_tensor"
            )().to(self.device)
            # generate a bunch of samples using different number of steps
            steps = [1, 2, 16] if stage == "val" else self.hparams.evaluate_mmd
            for step in tqdm(steps):
                samples = self.sample(steps=step, sz=val_set.shape[0])
                samples = torch.cat(samples, dim=0)
                # compute MMD
                mmd = self._compute_mmd(samples, val_set)
                del samples
                self.log(
                    f"{stage}/mmd-{step:03d}",
                    mmd,
                    prog_bar=True,
                    on_epoch=True,
                    on_step=False,
                )
        except Exception as e:
            print("Exception encountered during MMD evaluation:", e)

    def on_test_epoch_end(self) -> None:
        if self.hparams.evaluate_mmd:
            self._evaluate_mmd("test")

        # rama plots
        if self.hparams.tori_plot:
            batch = self.trainer.datamodule.get_test_tensor()
            self.plot_torus2d(batch)

        if self.hparams.earth_plot:
            batch = self.trainer.datamodule.get_test_tensor()
            self.plot_earth2d(batch)

    def on_validation_epoch_end(self) -> None:
        if self.hparams.evaluate_mmd and self.current_epoch % 10 == 0:
            self._evaluate_mmd("val")

    # From Riemannian-FM, META, all rights reserved, etc.

    @torch.no_grad()
    def plot_earth2d(self, batch):
        """
        Earth plots. From https://github.com/facebookresearch/riemannian-fm.
        """
        os.makedirs("figs", exist_ok=True)

        # Plot world map
        world = geopandas.read_file("https://naciscdn.org/naturalearth/110m/cultural/ne_110m_admin_0_countries.zip")
        ax = world.plot(figsize=(9, 4), antialiased=False, color="grey")

        # Plot model samples
        # samples = self.sample(batch.shape[0], batch.device)
        # samples = samples.cpu()
        # geometry = [Point(lonlat_from_cartesian(x) / np.pi * 180) for x in samples]
        # pts = geopandas.GeoDataFrame(geometry=geometry)
        # pts.plot(ax=ax, color="#1a9850", markersize=0.01, alpha=0.7)

        # Plot model likelihood
        N = 400
        x = np.linspace(-180.0, 180.0, N)  # longitude
        y = np.linspace(-90.0, 90.0, N)  # latitude
        X, Y = np.meshgrid(x, y)

        folder = f"figs/{self.name()}/"
        os.makedirs(folder, exist_ok=True)

        if os.path.exists(
            f"{folder}/{self.trainer.datamodule.hparams.dataset_file}-logps-{N}.npy"
        ):
            L = np.load(
                f"{folder}/{self.trainer.datamodule.hparams.dataset_file}-logps-{N}.npy"
            )
        else:
            lonlat = np.stack([Y.reshape(-1), X.reshape(-1)], axis=-1)
            xyz = cartesian_from_latlon(torch.tensor(lonlat) * np.pi / 180)
            logps = []
            for c in tqdm(torch.split(xyz, 8000)):
                c = c.to(batch).to(self.device)
                logps.append(-self.evaluate_nll(c).cpu().numpy())
            logps = np.concatenate(logps, axis=0)
            L = logps.reshape(N, N)
            np.save(
                f"{folder}/{self.trainer.datamodule.hparams.dataset_file}-logps-{N}.npy",
                L,
            )

        P = np.exp(L)
        cs = ax.contourf(
            X,
            Y,
            P,
            levels=np.linspace(0, 1, 11),
            alpha=0.7,
            extend="max",
            cmap="BuGn",
            antialiased=True,
        )

        # Plot data samples
        batch = batch.cpu()
        geometry = [Point(lonlat_from_cartesian(x) / np.pi * 180) for x in batch]
        pts = geopandas.GeoDataFrame(geometry=geometry)
        pts.plot(ax=ax, color="#d73027", markersize=0.01, alpha=0.7)

        cbar = plt.colorbar(cs, ax=ax, pad=0.01, ticks=[0, 1])
        cbar.ax.set_yticklabels(["0", "$\geq$1"])
        cbar.ax.set_ylabel("likelihood", fontsize=18, rotation=270, labelpad=10)
        ax.tick_params(axis="both", which="both", direction="in", length=3)
        cbar.ax.tick_params(axis="both", which="both", direction="in", length=3)
        cbar.set_alpha(0.7)

        # plt.axis("off")
        plt.xlim([-180, 180])
        plt.ylim([-90, 90])
        plt.xlabel("Longitude", fontsize=18)
        plt.ylabel("Latitude", fontsize=18)
        plt.tight_layout()
        plt.savefig(
            f"{folder}/{self.trainer.datamodule.hparams.dataset_file}-samples-{self.global_step:06d}.png",
            dpi=300,
        )
        plt.savefig(
            f"{folder}/{self.trainer.datamodule.hparams.dataset_file}-samples-{self.global_step:06d}.pdf"
        )
        plt.close()

    @torch.no_grad()
    def plot_torus2d(self, batch):
        """
        Rama plots. From https://github.com/facebookresearch/riemannian-fm.
        """
        os.makedirs("figs", exist_ok=True)

        plt.rcParams["axes.autolimit_mode"] = "round_numbers"

        plt.figure(figsize=(6.1, 5))
        ax = plt.gca()

        # Plot model samples
        # samples = self.sample(batch.shape[0], batch.device)
        # samples = samples.cpu().numpy()
        # plt.scatter(samples[..., 0], samples[..., 1], marker=".", c="C0", s=1)

        # Plot density
        N = 400
        x = np.linspace(-np.pi, np.pi, N)  # longitude
        y = np.linspace(-np.pi, np.pi, N)  # latitude
        X, Y = np.meshgrid(x, y)

        folder = f"figs/{self.name()}/"

        if os.path.exists(
            f"{folder}{self.trainer.datamodule.hparams.data_type}-logps-{N}.npy"
        ):
            L = np.load(
                f"{folder}{self.trainer.datamodule.hparams.data_type}-logps-{N}.npy"
            )
        else:
            os.makedirs(folder, exist_ok=True)
            inputs = np.stack([X.flatten(), Y.flatten()], axis=-1)
            # wrap to [0, 2pi]
            inputs = torch.tensor(inputs + np.pi).to(self.device, dtype=torch.float32)
            logps = []
            for c in tqdm(torch.split(inputs, 8000)):
                logps.append(-self.evaluate_nll(c).cpu().numpy())
            logps = np.concatenate(logps, axis=0)
            L = logps.reshape(N, N)
            np.save(
                f"{folder}{self.trainer.datamodule.hparams.data_type}-logps-{N}.npy", L
            )

        X = X / np.pi * 180
        Y = Y / np.pi * 180
        cs = ax.contourf(X, Y, L, alpha=0.9, cmap="Blues", antialiased=True)

        # Plot data samples
        batch = batch.cpu().numpy()[:10000]
        # batch = (batch + np.pi) % (2 * np.pi) - np.pi
        # batch = batch / np.pi * 180
        batch = (batch - np.pi) / np.pi * 180

        plt.scatter(
            batch[..., 0], batch[..., 1], marker=".", c="#d73027", s=0.05, alpha=0.7
        )
        plt.xlim([-180, 180])
        plt.ylim([-180, 180])
        ax.set_aspect("equal")
        plt.xlabel(r"$\phi$", fontsize=18)
        plt.ylabel(r"$\psi$", fontsize=18, rotation=0)

        plt.axhline(y=0.0, color="black", linestyle="--", alpha=0.8, linewidth=0.5)
        plt.axvline(x=0.0, color="black", linestyle="--", alpha=0.8, linewidth=0.5)

        cbar = plt.colorbar(cs, ax=ax, pad=0.01)
        cbar.ax.set_ylabel("log likelihood", fontsize=18, rotation=270, labelpad=10)
        ax.tick_params(axis="both", which="both", direction="in", length=3)
        cbar.ax.tick_params(axis="both", which="both", direction="in", length=3)

        plt.tight_layout()
        plt.savefig(f"{folder}{self.trainer.datamodule.hparams.data_type}.pdf")
        plt.close()
