from torch.utils.data import DataLoader
from .dataset import COCOSTRDataset, CustomCollate


def get_data(cfg, is_train):
    dataset_name = cfg.DATASETS.TRAIN if is_train else cfg.DATASETS.TEST
    dataset = COCOSTRDataset(dataset_name, cfg, is_train)
    dataloader = DataLoader(
        dataset,
        batch_size=cfg.SOLVER.IMS_PER_BATCH if is_train else 1,
        shuffle=is_train,
        num_workers=cfg.DATALOADER.NUM_WORKERS,
        collate_fn=CustomCollate(dataset, is_train),
        pin_memory=True,
        drop_last=is_train,
    )
    dataloader.num_samples = len(dataset)
    dataloader.num_batches = len(dataloader)
    return dataloader
