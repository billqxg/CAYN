import json
import argparse
import os.path as osp
import numpy as np
import string
from PIL import Image
from xml.etree.ElementTree import ElementTree


def filter_word(text):
    chars = string.ascii_lowercase + string.digits
    char_list = [c for c in text if c in chars]
    new_text = "".join(char_list)
    return new_text


def gen_query(image_infos):
    queries = []
    for image_info in image_infos:
        for text in image_info["texts"]:
            if text not in queries:
                queries.append(text)
    return queries


def gen_query_gt(image_infos):
    queries = gen_query(image_infos)
    y_trues = gen_gt(image_infos, queries)
    return queries, y_trues


def gen_gt(image_infos, queries):
    y_trues = np.zeros((len(queries), len(image_infos)), dtype=np.int8)
    for idx, image_info in enumerate(image_infos):
        for text in image_info["texts"]:
            if text in queries:
                y_trues[queries.index(text), idx] = 1
    return y_trues.tolist()


def gen_image_dict(image_infos, img_dir):
    image_fns = [info['image_name'] for info in image_infos]
    images = gen_image_dict_fn(image_fns, img_dir)
    return images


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


def convert_svt(gt_path, img_path, out_json_name):
    image_infos = []
    tree = ElementTree()
    tree.parse(gt_path)
    for obj in tree.findall("image"):
        image_name = obj.find("imageName").text
        image_name = osp.basename(image_name)
        image_info = {"image_name": image_name}
        texts = []
        for sub_obj in obj.findall("taggedRectangles/taggedRectangle"):
            text = sub_obj.find("tag").text.lower()
            text = filter_word(text)
            texts.append(text)
        texts = np.array(texts, dtype=np.str_)
        image_info["texts"] = texts
        image_infos.append(image_info)

    images = gen_image_dict(image_infos, img_path)
    queries, y_trues = gen_query_gt(image_infos)

    categories = [{'id': 1, 'name': 'latin', 'supercategory': 'text'}]
    out_json = {'images':images, 'categories': categories, 'queries': queries, "y_trues": y_trues}
    with open(out_json_name, 'w', encoding='utf-8') as fw:
        fw.write(json.dumps(out_json))
    print(f'Write {out_json_name}.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Prepare SVT dataset.')
    parser.add_argument('--data-root', default='data', help='path to image folder')
    args = parser.parse_args()

    root_path = osp.join(args.data_root, 'svt1')
    out_json = osp.join(root_path, 'svt.json')
    img_path = osp.join(root_path, 'img')
    gt_path = osp.join(root_path, 'test.xml')
    convert_svt(gt_path, img_path, out_json)
