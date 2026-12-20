from torch.utils.data import IterableDataset, DataLoader
from dataset_creator import sample_batch
import torch, random

class DatasetStream(IterableDataset):
    def __init__(self, batch_size):
        self.batch_size = batch_size

    def __iter__(self):
        while True:
            yield sample_batch(self.batch_size)

def worker_init_fn(worker_id):
    seed = torch.initial_seed()
    random.seed(seed)

def get_loader(batch_size, num_workers):
    dataset = DatasetStream(batch_size=batch_size)
    return DataLoader(
        dataset,
        batch_size=None,          
        num_workers=num_workers, 
        pin_memory=True,         
        prefetch_factor=2,       
        persistent_workers=True, 
        worker_init_fn=worker_init_fn,
    )