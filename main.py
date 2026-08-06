import os
import os.path as osp
import glob
import logging
import torch
import argparse
import torch
import numpy as np
from torch import optim

from datasets import get_data
from models import CustomCLIP
from engine import train_one_epoch, evaluate
from utils import setup_logging, const_lr
from cfg import get_cfg
from natsort import natsorted

    
def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config-file", default="configs/base.yaml")
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument(
        "opts",
        default=None,
        nargs=argparse.REMAINDER,
        help="modify config options using the command-line",
    )
    args = parser.parse_args()
    return args


def setup_cfg(args):
    cfg = get_cfg()
    cfg.merge_from_file(args.config_file)
    cfg.merge_from_list(args.opts)
    cfg.freeze()
    return cfg


def main():

    args = parse_args()
    cfg = setup_cfg(args)
    args.world_size = 1

    output_dir = cfg.OUTPUT_DIR
    os.makedirs(output_dir, exist_ok=True)

    mode = "test" if args.eval_only else "train"
    log_path = osp.join(output_dir, f"{mode}_{cfg.MODEL.CLIP_NAME}.log".lower())
    setup_logging(log_path, logging.INFO)
    logging.info("-" * 40)

    if not args.eval_only:
        train_dataloader = get_data(cfg, is_train=True)
    else:
        val_dataloader = get_data(cfg, is_train=False)

    device = cfg.MODEL.DEVICE
    model = CustomCLIP(cfg).float()
    model.to(device)

    if args.eval_only:
        model.eval()
        logging.info(f"Inference image size: {cfg.INPUT.IMAGE_SIZE}.")
        weights = cfg.MODEL.WEIGHTS
        if len(weights) == 0:
            weights_all = natsorted(glob.glob(osp.join(cfg.OUTPUT_DIR, "*.pt")))
        else:
            weights_all = [weights]
        assert len(weights_all) != 0, "no weights found!"
        results = []
        for weights in weights_all:
            logging.info(f"Loading checkpoint from {weights}.")
            model_load = torch.load(weights)
            state_dict = model_load['state_dict']
            model.load_state_dict(state_dict)
            res = evaluate(model, val_dataloader, device, cfg)
            results.append(res)
        itc_mAP = results[np.argmax([res['itc_mAP'] for res in results])]['itc_mAP']
        logging.info(f"Best itc mAP: {(itc_mAP*100):.2f}%.")
        if cfg.MODEL.USE_ITM:
            best_itm_mAP = results[np.argmax([res['itm_mAP'] for res in results])]['itm_mAP']
            logging.info(f"Best itm mAP: {(best_itm_mAP*100):.2f}% (top-{cfg.TEST.K_TEST}).")
        return itc_mAP
    
    optimizer = optim.AdamW(model.parameters(), lr=cfg.SOLVER.BASE_LR, weight_decay=cfg.SOLVER.WEIGHT_DECAY)
    n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logging.info(f"Total number of optimized params: {n_parameters}.")
    total_steps = train_dataloader.num_batches * cfg.SOLVER.MAX_EPOCH
    scheduler = const_lr(optimizer, cfg.SOLVER.BASE_LR, cfg.SOLVER.WARMUP_ITERS, total_steps)

    start_epoch = 0
    for epoch in range(start_epoch, cfg.SOLVER.MAX_EPOCH):
        train_one_epoch(model, train_dataloader, optimizer, scheduler, device, epoch, args, cfg)
        completed_epoch = epoch + 1
        checkpoint_dict = {
            "epoch": completed_epoch,
            "state_dict": model.state_dict(),
            "optimizer": optimizer.state_dict(),
        }
        if completed_epoch == cfg.SOLVER.MAX_EPOCH or (
            cfg.SOLVER.CHECKPOINT_PERIOD > 0 and (completed_epoch % cfg.SOLVER.CHECKPOINT_PERIOD) == 0):
            torch.save(
                checkpoint_dict,
                osp.join(output_dir, f"epoch_{completed_epoch}.pt"),
            )


if __name__ == "__main__":
    main()
