import os.path as osp
import logging
from PIL import Image, ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True
import torch
from torch.utils.data import Dataset, default_collate
from pycocotools.coco import COCO
import clip

from .transforms import get_custom_preprocess


def gen_dataset_infos(dataset_name, data_root="datasets"):
    _PREDEFINED_SPLITS = {
    "mltr_train": ("MLT2017/train_images", "MLT2017/mltr_train.json"),
    "svt": ("svt1/img", "svt1/svt.json"),
    "str": ("IIIT_STR_V1.0/imgDatabase", "IIIT_STR_V1.0/str.json"),
    "ttr": ("totaltext/test_images", "totaltext/ttr_test.json"),
    }
    image_root, json_file = _PREDEFINED_SPLITS[dataset_name]
    return osp.join(data_root, image_root), osp.join(data_root, json_file)


class COCOSTRDataset(Dataset):
    def __init__(self, ds_name, cfg, is_train):
        logging.info(f"Loading {ds_name.upper()} dataset.")
        self.ds_name = ds_name
        self.is_train = is_train
        img_folder, ann_file = gen_dataset_infos(ds_name, cfg.DATA_ROOT)
        self.img_folder = img_folder
        self.coco = COCO(ann_file)
        self.anns = self._load_target()
        self.queries = self.coco.dataset['queries']
        self.y_trues = torch.tensor(self.coco.dataset['y_trues'])
        self.tokenize = clip.tokenize
        preprocess = get_custom_preprocess(cfg.INPUT.IMAGE_SIZE, cfg.INPUT.PAD_DIVISOR)
        self.preprocess = preprocess
        self.cfg = cfg

    def _load_target(self):
        if self.is_train:
            anns = self.coco.dataset['annotations']
        else:
            anns = self.coco.dataset['images']
        return anns
    
    def __len__(self):
        return len(self.anns)
    
    def _preprocess_text(self, text):
        text = self.cfg.MODEL.TEXT_PREFIX + text + self.cfg.MODEL.TEXT_SUFFIX
        text = self.tokenize(text)[0]
        return text
    
    def _preprocess_annotation(self, annotation):
        text = self._preprocess_text(annotation['transcription'])
        target = {
            'text_id': annotation['transcription_id'],
            'text': text,
        }
        return target

    def __getitem__(self, idx):
        annotation = self.anns[idx]
        key = 'image_id' if self.is_train else 'id'
        file_name = self.coco.loadImgs(annotation[key])[0]['file_name']
        image = Image.open(osp.join(self.img_folder, file_name))
        image = self.preprocess(image)
        batch = {'image_id': annotation[key], 'image':image}
        if self.is_train:
            target = self._preprocess_annotation(annotation)
            batch.update(target)
        return batch
    

class CustomCollate(object):
    def __init__(self, dataset, is_train):
        self.ds = dataset
        self.is_train = is_train

    def __call__(self, batch):
        batch = default_collate(batch)
        if self.is_train:
            label = torch.stack([self.ds.y_trues[idx][batch['image_id']] for idx in batch['text_id']])
            batch.update(label=label)
        return batch
