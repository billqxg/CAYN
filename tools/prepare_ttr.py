import os
import os.path as osp
import json
import argparse
import scipy.io as sio
import numpy as np
import string
from PIL import Image
from tqdm import tqdm
from natsort import natsorted


def filter_word(text):
    chars = string.ascii_lowercase + string.digits
    char_list = [c for c in text if c in chars]
    new_text = "".join(char_list)
    return new_text


def gen_gt(image_infos, queries):
    y_trues = np.zeros((len(queries), len(image_infos)), dtype=np.int8)
    for idx, image_info in enumerate(image_infos):
        for text in image_info["texts"]:
            if text in queries:
                y_trues[queries.index(text), idx] += 1
    return y_trues.tolist()


def convert(img_dir, gt_dir, out_json_name, split):
    images = []
    annotations = []
    categories = [{'id': 1, 'name': 'latin', 'supercategory': 'text'}]
    img_fns = natsorted(os.listdir(img_dir))
    img_id = 0
    ann_id = 0
    image_infos = []
    queries = []

    for _, img_fn in tqdm(enumerate(img_fns)):
        img_path = osp.join(img_dir, img_fn)
        img = Image.open(img_path)
        width, height = img.size

        if split == 'train':
            gt_path = osp.join(gt_dir, 'gt_' + img_fn).replace('.jpg', '.mat').replace('.JPG', '.mat')
        else:
            gt_path = osp.join(gt_dir, 'poly_gt_' + img_fn).replace('.jpg', '.mat').replace('.JPG', '.mat')
        fp = sio.loadmat(gt_path)

        texts = []
        image_annotations = []
        gt_attr = 'gt' if split == 'train' else 'polygt'
        for ann in fp[gt_attr]:            
            transcription = ann[4][0].lower()
            if len(ann[4]) == 0 or '#' in ann[4][0]:
                continue

            # filter words by string length
            transcription = filter_word(transcription)
            if len(transcription) < 3:
                continue

            if transcription in queries:
                transcription_id = queries.index(transcription)
            else:
                transcription_id = len(queries)
                queries.append(transcription)
            annotation = {'id': ann_id, 'image_id': img_id, 'category_id': 1, 
                          'transcription': transcription, 'transcription_id': transcription_id}

            ann_id += 1
            image_annotations.append(annotation)
        if len(image_annotations) > 0:
            texts = [ann['transcription'] for ann in image_annotations]
            image_infos.append({"image_name": img_fn, "texts": texts})
            image = {'id': img_id, 'file_name': img_fn, 'width': width, 'height': height}
            img_id += 1        
            images.append(image)
            annotations.extend(image_annotations)

    out_json = {'images':images, 'annotations':annotations, 'categories':categories}
    y_trues = gen_gt(image_infos, queries)
    if split == 'test':
        topk_idx = (np.array(y_trues).sum(1) >= 4).nonzero()
        queries =  np.array(queries)[topk_idx].tolist()
        y_trues = np.array(y_trues)[topk_idx]
        y_trues[y_trues > 1] = 1
        y_trues = y_trues.tolist()
    out_json['queries'] = queries
    out_json['y_trues'] = y_trues
    with open(out_json_name, 'w', encoding='utf-8') as fw:
        fw.write(json.dumps(out_json))
    print(f'Write {out_json_name}, {len(images)} images, {len(annotations)} anns, {len(queries)} queries.')
    return ann_id


def parse_args():
    parser = argparse.ArgumentParser(description='Convert TTR dataset.')
    parser.add_argument('--data-root', default='data', help='root path')
    parser.add_argument(
        '-s', '--split', default='test', choices=["train", "test"], help='data split')
    args = parser.parse_args()
    return args


def main():
    args = parse_args()
    split = args.split

    root_path = osp.join(args.data_root, "totaltext")
    json_name = osp.join(root_path, f'ttr_{split}.json')
    img_dir = osp.join(root_path, split + '_images')
    gt_dir = os.path.join(root_path, split + '_gts')
    print(f'Converting {split} into {json_name}')
    convert(img_dir, gt_dir, json_name, split)


if __name__ == '__main__':
    main()
