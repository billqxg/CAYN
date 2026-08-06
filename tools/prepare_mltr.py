import os
import os.path as osp
import json
import argparse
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
                y_trues[queries.index(text), idx] = 1
    return y_trues.tolist()


def convert(img_dir, gt_dir, out_json_name):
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

        gt_path = osp.join(gt_dir, 'gt_' + osp.splitext(img_fn)[0] + '.txt')
        with open(gt_path, 'r', encoding='utf-8') as fr:
            lines = fr.readlines()

        texts = []
        image_annotations = []
        for line in lines:
            line = line.strip()
            strs = line.split(',')
            script = strs[8]
            transcription = strs[9].lower()
            if script != "Latin" or transcription == '###':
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
        # discard empty images
        if len(image_annotations) > 0:
            texts = [ann['transcription'] for ann in image_annotations]
            image_infos.append({"image_name": img_fn, "texts": texts})
            image = {'id': img_id, 'file_name': img_fn, 'width': width, 'height': height}
            img_id += 1        
            images.append(image)
            annotations.extend(image_annotations)


    out_json = {'images':images, 'annotations':annotations, 'categories':categories}
    out_json['queries'] = queries
    y_trues = gen_gt(image_infos, queries)
    out_json['y_trues'] = y_trues
    with open(out_json_name, 'w', encoding='utf-8') as fw:
        fw.write(json.dumps(out_json))  # ensure_ascii=False
    print(f'Write {out_json_name}, {len(images)} images, {len(annotations)} anns, {len(queries)} queries.')
    return ann_id


def parse_args():
    parser = argparse.ArgumentParser(description='Convert MLT to MLT-Retrieval format')
    parser.add_argument('--data-root', default='data', help='root path')
    parser.add_argument(
        '-s', '--split', default='train', choices=["train", "val"], help='data split')
    args = parser.parse_args()
    return args


def main():
    args = parse_args()
    split = args.split

    root_path = osp.join(args.data_root, 'MLT2017')
    json_name = osp.join(root_path, f'mltr_{split}_wbox.json')
    img_dir = osp.join(root_path,  f'{split}_images')
    gt_dir = osp.join(root_path,  f'{split}_gts')
    print(f'Converting {split} into {json_name}')
    convert(img_dir, gt_dir, json_name)


if __name__ == '__main__':
    main()
