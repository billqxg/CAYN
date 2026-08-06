### Dataset preparation
- Training: 
  - MLT-5k from [MLT2017]((https://rrc.cvc.uab.es/?ch=8&com=downloads))
- Evaluation: 
  - [SVT](http://www.iapr-tc11.org/mediawiki/index.php?title=The_Street_View_Text_Dataset)
  - [IIIT_STR](https://cvit.iiit.ac.in/research/projects/cvit-projects/the-iiit-scene-text-retrieval-str-dataset)
  - [TTR](https://github.com/cs-chan/Total-Text-Dataset)
- Data organization:
  - data/
    - MLT2017
      - train_images
      - train_gts
    - svt1
    - IIIT_STR_V1.0
    - totaltext
      - test_images
      - test_gts

#### Convert datasets
```bash
python tools/prepare_mltr.py
python tools/prepare_svt.py
python tools/prepare_str.py
python tools/prepare_ttr.py
```