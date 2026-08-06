## CAYN
Official implementation of the CVPR 2025 paper "[CLIP is Almost All You Need: Towards Parameter-Efficient Scene Text Retrieval without OCR](https://ieeexplore.ieee.org/abstract/document/11094763)"

### Installation
```bash
# create env
conda create -n cayn python=3.8
conda activate cayn
# install torch torchvision
pip install torch==1.13.0 torchvision==0.14.0
# install other pkgs
pip install -r requirements.txt
```

### Data Preparation
Refer to [tools/README.md](tools/README.md)

### Training
```bash
CUDA_VISIBLE_DEVICES=0 python main.py --config-file configs/vpa_itm_rn50.yaml
```

### Evaluation
```bash
CUDA_VISIBLE_DEVICES=1 python main.py --config-file configs/vpa_itm_rn50.yaml --eval-only MODEL.WEIGHTS output/vpa_itm_rn50/epoch_6.pt
```

### Citation
```bash
@inproceedings{qin2025cayn,
  author={Qin, Xugong and Zhang, Peng and Ou Yang, Jun Jie and Zeng, Gangyan and Li, Yubo and Wang, Yuanyuan and Zhang, Wanqian and Dai, Pengwen},
  booktitle={2025 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)}, 
  title={CLIP is Almost All You Need: Towards Parameter-Efficient Scene Text Retrieval without OCR}, 
  year={2025},
  pages={24873-24883}
}
  ```