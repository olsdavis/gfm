import os
from csv import reader
import numpy as np
from lightning import LightningDataModule
import torch
from torch.utils.data import Dataset, DataLoader, random_split

from gfm.data.components.expand import ExpandDataset
from gfm.data.components.util import cartesian_from_latlon


def load_csv(filename):
    file = open(filename, "r")
    lines = reader(file)
    dataset = np.array(list(lines)[1:]).astype(np.float64)
    return dataset


class EarthData(Dataset):
    dim = 3

    def __init__(self, dirname, filename):
        filename = os.path.join(dirname, filename)
        dataset = load_csv(filename)
        dataset = torch.Tensor(dataset)
        self.latlon = dataset
        self.data = cartesian_from_latlon(dataset / 180 * torch.pi)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]


class Volcano(EarthData):
    def __init__(self, dirname):
        super().__init__(dirname, "volcano.csv")


class Earthquake(EarthData):
    def __init__(self, dirname):
        super().__init__(dirname, "earthquake.csv")


class Fire(EarthData):
    def __init__(self, dirname):
        super().__init__(dirname, "fire.csv")


class Flood(EarthData):
    def __init__(self, dirname):
        super().__init__(dirname, "flood.csv")


class EarthDataModule(LightningDataModule):
    """
    Earth datasets.
    """

    def __init__(
        self,
        data_dir: str = "data/earth_data",
        dataset_file: str = "volcano",
        batch_size: int = 64,
        num_workers: int = 0,
        pin_memory: bool = False,
    ):
        """Initialize a `EarthDataModule`.

        :param data_dir: The data directory. Defaults to `"data/"`.
        :param batch_size: The batch size. Defaults to `64`.
        :param num_workers: The number of workers. Defaults to `0`.
        :param pin_memory: Whether to pin memory. Defaults to `False`.
        """
        super().__init__()

        self.save_hyperparameters(logger=False)

        self.data_train = None
        self.data_val = None
        self.data_test = None

        self.batch_size_per_device = batch_size

    def prepare_data(self):
        pass

    def setup(self, stage: str | None = None):
        expand_factor = 1
        if self.hparams.dataset_file == "volcano":
            expand_factor = 1550
        elif self.hparams.dataset_file == "earthquake":
            expand_factor = 210
        elif self.hparams.dataset_file == "fire":
            expand_factor = 100
        elif self.hparams.dataset_file == "flood":
            expand_factor = 260
        # Divide batch size by the number of devices.
        if self.trainer is not None:
            if self.hparams.batch_size % self.trainer.world_size != 0:
                raise RuntimeError(
                    f"Batch size ({self.hparams.batch_size}) is not divisible by the number of devices ({self.trainer.world_size})."
                )
            self.batch_size_per_device = (
                self.hparams.batch_size // self.trainer.world_size
            )

        # load and split datasets only if not loaded already
        if not self.data_train and not self.data_val and not self.data_test:
            dataset = EarthData(
                dirname=self.hparams.data_dir,
                filename=f"{self.hparams.dataset_file}.csv",
            )
            n_val = int(0.1 * len(dataset))
            n_test = int(0.1 * len(dataset))
            n_train = len(dataset) - n_val - n_test
            data_train, self.data_val, self.data_test = random_split(
                dataset,
                [n_train, n_val, n_test],
                generator=torch.Generator().manual_seed(42),
            )
            self.data_train = ExpandDataset(data_train, expand_factor=expand_factor)

    def train_dataloader(self) -> DataLoader:
        """
        Create and return the train dataloader.
        """
        return DataLoader(
            dataset=self.data_train,
            batch_size=self.batch_size_per_device,
            num_workers=self.hparams.num_workers,
            pin_memory=self.hparams.pin_memory,
            shuffle=True,
        )

    def val_dataloader(self) -> DataLoader:
        """
        Create and return the validation dataloader.
        """
        return DataLoader(
            dataset=self.data_val,
            batch_size=self.batch_size_per_device,
            num_workers=self.hparams.num_workers,
            pin_memory=self.hparams.pin_memory,
            shuffle=False,
        )

    def test_dataloader(self) -> DataLoader:
        """
        Create and return the test dataloader.
        """
        return DataLoader(
            dataset=self.data_test,
            batch_size=self.batch_size_per_device,
            num_workers=self.hparams.num_workers,
            pin_memory=self.hparams.pin_memory,
            shuffle=False,
        )

    def get_test_tensor(self) -> torch.Tensor:
        """
        Get the full test set as a tensor.
        """
        if self.data_test is None:
            raise RuntimeError("The test set is not available.")
        return torch.stack([self.data_test[i] for i in range(len(self.data_test))])


# do not eval MMD on validation set
