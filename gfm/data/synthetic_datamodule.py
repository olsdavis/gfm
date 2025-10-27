from lightning import LightningDataModule
import torch
from torch import Tensor
from torch.utils.data import Dataset, DataLoader
from geoopt import PoincareBall


class HyperbolicDatasetPair(Dataset):
    def __init__(self, n, distance=0.6, std=0.7):
        self.distance = distance
        self.std = std
        # sign0 = -1.0
        sign1 = torch.tensor(1.0)
        # mean0 = torch.tensor([self.distance, self.distance]) * sign0
        mean1 = torch.tensor([-self.distance, self.distance]) * sign1
        self.data = []
        for _ in range(n):
            # x0 = PoincareBall().wrapped_normal(2, mean=mean0, std=self.std)
            x1 = PoincareBall().wrapped_normal(2, mean=mean1, std=self.std)
            # self.data += [{"x0": x0, "x1": x1}]
            self.data += [x1]
        print("Done!")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]

    def as_tensor(self) -> Tensor:
        return torch.stack(self.data, dim=0)


class SyntheticDataModule(LightningDataModule):
    def __init__(
        self,
        data_type: str = "hyperbolic",
        batch_size: int = 64,
        num_workers: int = 0,
        pin_memory: bool = False,
    ):
        super().__init__()
        self.save_hyperparameters(logger=False)

    def setup(self, stage: str | None = None) -> None:
        sz = 20_000
        n_val = int(0.1 * sz)
        n_test = int(0.1 * sz)
        n_train = sz - n_val - n_test
        if self.hparams.data_type == "hyperbolic":
            self.data_train = HyperbolicDatasetPair(n_train)
            self.data_val = HyperbolicDatasetPair(n_val)
            self.data_test = HyperbolicDatasetPair(n_test)
        else:
            raise ValueError(f"unknown dataset: '{self.hparams.data_type}'")

    def train_dataloader(self) -> DataLoader:
        """Create and return the train dataloader.

        :return: The train dataloader.
        """
        return DataLoader(
            dataset=self.data_train,
            batch_size=self.hparams.batch_size,
            num_workers=self.hparams.num_workers,
            pin_memory=self.hparams.pin_memory,
            shuffle=True,
        )

    def val_dataloader(self) -> DataLoader:
        """Create and return the validation dataloader.

        :return: The validation dataloader.
        """
        return DataLoader(
            dataset=self.data_val,
            batch_size=self.hparams.batch_size,
            num_workers=self.hparams.num_workers,
            pin_memory=self.hparams.pin_memory,
            shuffle=False,
        )

    def test_dataloader(self) -> DataLoader:
        """Create and return the test dataloader.

        :return: The test dataloader.
        """
        return DataLoader(
            dataset=self.data_test,
            batch_size=self.hparams.batch_size,
            num_workers=self.hparams.num_workers,
            pin_memory=self.hparams.pin_memory,
            shuffle=False,
        )

    def get_val_tensor(self) -> Tensor:
        return self.data_val.as_tensor()

    def get_test_tensor(self) -> Tensor:
        return self.data_test.as_tensor()
