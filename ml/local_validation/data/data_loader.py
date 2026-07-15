from torch.utils.data import DataLoader
from data.dataset import Dataset
from torch import cuda

class DataLoaderFactory:
    def __init__(
        self, 
        batch_size: int = 32, 
        shuffle: bool = True
    ):
        self.batch_size = batch_size
        self.shuffle = shuffle

    def create_dataloader(self, dataset: Dataset) -> DataLoader:
        return DataLoader(
            dataset, 
            batch_size=self.batch_size, 
            shuffle=self.shuffle, 
            num_workers=0, #4, 
            pin_memory=cuda.is_available() # GPUならTrue
        )