import logging
import math
import time
import torch
import torch.nn.functional as F
import numpy as np
from tqdm import tqdm
from PIL import Image
from sklearn.metrics import average_precision_score
try:
    from torchvision.transforms import InterpolationMode
    BICUBIC = InterpolationMode.BICUBIC
except ImportError:
    BICUBIC = Image.BICUBIC


class AverageMeter(object):
    """Computes and stores the average and current value"""

    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def move_to_gpu(batch, device):
    for k, v in batch.items():
        batch[k] = v.to(device)
    return batch


def train_one_epoch(model, dataloader, optimizer, scheduler, device, epoch, args, cfg):
    num_batches_per_epoch = dataloader.num_batches
    sample_digits = math.ceil(math.log(dataloader.num_samples + 1, 10))

    losses_m = {}
    batch_time_m = AverageMeter()
    data_time_m = AverageMeter()
    end = time.time()
    
    for i, batch in enumerate(dataloader):
        step = num_batches_per_epoch * epoch + i
        scheduler(step)

        move_to_gpu(batch, device)
        
        data_time_m.update(time.time() - end)
        optimizer.zero_grad()

        losses = model(batch)
        total_loss = sum([v for k, v in losses.items()])
        total_loss.backward()
        
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.SOLVER.CLIP_GRADIENTS.CLIP_VALUE, norm_type=cfg.SOLVER.CLIP_GRADIENTS.NORM_TYPE)
        optimizer.step()

        batch_time_m.update(time.time() - end)
        end = time.time()
        batch_count = i + 1

        if i % cfg.TRAIN.LOG_PERIOD == 0 or batch_count == num_batches_per_epoch:
            batch_size = len(batch['image'])
            num_samples = batch_count * batch_size * args.world_size
            samples_per_epoch = dataloader.num_samples
            percent_complete = 100.0 * batch_count / num_batches_per_epoch
            for key, val in losses.items():
                if key not in losses_m:
                    losses_m[key] = AverageMeter()
                losses_m[key].update(val.item(), batch_size)
            loss_log = " ".join(
                [
                    f"{loss_name.capitalize()}: {loss_m.val:#.5g} ({loss_m.avg:#.5g})" 
                    for loss_name, loss_m in losses_m.items()
                ]
            )
            samples_per_second =  cfg.SOLVER.IMS_PER_BATCH * args.world_size / batch_time_m.val
            samples_per_second_per_gpu = cfg.SOLVER.IMS_PER_BATCH / batch_time_m.val
            logging.info(
                f"Train Epoch: {epoch+1} [{num_samples:>{sample_digits}}/{samples_per_epoch} ({percent_complete:.0f}%)] "
                f"Data (t): {data_time_m.avg:.3f} "
                f"Batch (t): {batch_time_m.avg:.3f}, {samples_per_second:#g}/s, {samples_per_second_per_gpu:#g}/s/gpu "
                f"LR: {optimizer.param_groups[0]['lr']:5f} " + loss_log
            )
            batch_time_m.reset()
            data_time_m.reset()


@torch.no_grad()
def evaluate(model, dataloader, device, cfg):
    y_trues = dataloader.dataset.y_trues.cpu().numpy()
    use_itm = cfg.MODEL.USE_ITM
    tmp_device = "cpu" if dataloader.dataset.ds_name == "str" else "cuda"
    texts = torch.stack([dataloader.dataset._preprocess_text(q) for q in dataloader.dataset.queries]).to(device)
    if use_itm:
        text_embeds, text_feats = model.encode_text(texts, return_full_features=True)
    else:
        text_embeds = model.encode_text(texts)
    text_embeds = F.normalize(text_embeds, dim=-1)

    image_embeds = []
    image_feats = []
    for i, batch in tqdm(enumerate(dataloader)):
        image = batch['image'].to(device)
        if use_itm:
            image_embed, image_feat = model.encode_image(image, return_full_features=True)
            image_feats.append(image_feat.to(tmp_device))
        else:
            image_embed = model.encode_image(image)
        image_embeds.append(image_embed)
    image_embeds = torch.cat(image_embeds)
    image_embeds = F.normalize(image_embeds, dim=-1)
    y_scores =  text_embeds @ image_embeds.T
    itc_scores = y_scores.clone()  # [427, 249]
    
    if use_itm:
        image_feats = torch.cat(image_feats)
        for i, sims in enumerate(y_scores):
            topk_sim, topk_idx = sims.topk(cfg.TEST.K_TEST, dim=0)
            lf = text_feats[[i]].expand(cfg.TEST.K_TEST, -1, -1)
            vf = image_feats[topk_idx.to(tmp_device)].to(device)            
            score, attn_weights = model.itm_forward(vf, lf)
            score = F.softmax(score, dim=-1)[:, 1]
            y_scores[i, topk_idx] = score + topk_sim
        itm_scores = y_scores.clone()

    # evalution
    itc_scores = itc_scores.cpu().numpy()
    itc_mAP, itc_APs = meanAP(itc_scores, y_trues)
    eval_log = f"mAP: {(itc_mAP*100):.2f}%."
    result = {"itc_mAP": itc_mAP}
    if use_itm:
        itm_scores = itm_scores.cpu().numpy()
        itm_mAP, itm_APs = meanAP(itm_scores, y_trues)
        eval_log += f" After reranking top-{cfg.TEST.K_TEST}, mAP: {(itm_mAP*100):.2f}%."
        result.update(itm_mAP=itm_mAP)
    logging.info(eval_log)
    print(eval_log)
    return result


def meanAP(preds, trues):
    APs = []
    for y_scores, y_trues in zip(preds, trues):
        AP = average_precision_score(y_trues, y_scores)
        APs.append(AP)
    APs = np.array(APs)
    mAP = APs.mean()
    return mAP, APs
