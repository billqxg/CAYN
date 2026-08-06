import os
import os.path as osp
import scipy.io as sio
import numpy as np
import json
import string
import argparse
from PIL import Image
from natsort import natsorted


def filter_word(text):
    chars = string.ascii_lowercase + string.digits
    char_list = [c for c in text if c in chars]
    new_text = "".join(char_list)
    return new_text


def gen_image_dict_fn(image_fns, img_dir):
    images = []
    for idx, img_fn in enumerate(image_fns):
        img_path = osp.join(img_dir, img_fn)
        img = Image.open(img_path)
        width, height = img.size
        image = {
            'id': idx, 'file_name': img_fn, 
            'width': width, 'height': height}  
        images.append(image)
    return images


def convert_str(gt_path, image_path, out_json_name):
    infos = sio.loadmat(gt_path)['data'][0]
    queries = []
    image_list = []
    for info in infos:
        q_tmp, img_tmp = info
        query = filter_word(q_tmp[0][0][0].lower())
        queries.append(query)
        imgs = [img[0][0] for img in img_tmp]
        image_list.append(imgs)

    image_fns = natsorted(os.listdir(image_path))
    images = gen_image_dict_fn(image_fns, image_path)
    y_trues = np.zeros((len(queries), len(images)), dtype=np.int8)
    for idx, query in enumerate(queries):
        for fn in image_list[idx]:
            y_trues[idx, image_fns.index(fn)] = 1

    categories = [{'id': 1, 'name': 'latin', 'supercategory': 'text'}]
    out_json = {'images':images, 'categories': categories, 'queries': queries, "y_trues": y_trues.tolist()}
    with open(out_json_name, 'w', encoding='utf-8') as fw:
        fw.write(json.dumps(out_json))
    print(f'Write {out_json_name}.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Prepare STR dataset.')
    parser.add_argument('--data-root', default='data', help='path to image folder')
    args = parser.parse_args()

    root_path = osp.join(args.data_root, 'IIIT_STR_V1.0')
    out_json = osp.join(root_path, 'str.json')
    gt_path = osp.join(root_path, "data.mat")
    img_path = osp.join(root_path, "imgDatabase")
    convert_str(gt_path, img_path, out_json)
