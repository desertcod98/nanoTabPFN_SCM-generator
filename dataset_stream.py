from torch.utils.data import IterableDataset, DataLoader
from dataset_creator import sample_batch
import torch, random

class DatasetStream(IterableDataset):
    def __init__(self, batch_size, max_classes):
        self.batch_size = batch_size
        self.max_classes = max_classes

    def __iter__(self):
        while True:
            yield sample_batch(self.batch_size, self.max_classes)

def worker_init_fn(worker_id):
    seed = torch.initial_seed()
    random.seed(seed)

def get_loader(batch_size, num_workers, max_classes):
    dataset = DatasetStream(batch_size=batch_size, max_classes=max_classes)
    return DataLoader(
        dataset,
        batch_size=None,          
        num_workers=num_workers, 
        pin_memory=True,         
        prefetch_factor=2,       
        persistent_workers=True, 
        worker_init_fn=worker_init_fn,
    )