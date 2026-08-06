import torch
from torch import nn
import torch.nn.functional as F
import clip


class VPAdapter(nn.Module):
    def __init__(
        self,
        d_model=768,
        reduction=32,
        d_out=None,
    ):
        super().__init__()
        self.n_embd = d_model
        self.down_size = d_model // reduction
        self.d_out = d_out if d_out is not None else d_model

        self.down_proj = nn.Linear(self.n_embd, self.down_size)
        self.up_proj = nn.Linear(self.down_size, self.d_out)
        self.sf_proj = nn.Linear(self.down_size, self.d_out)

    def forward(self, x):
        down = F.relu(self.down_proj(x))
        up = self.up_proj(down)
        output = x + up * torch.sigmoid(self.sf_proj(down))
        return output
 

class CustomCLIP(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.device = cfg.MODEL.DEVICE
        clip_model, _ = clip.load(cfg.MODEL.CLIP_NAME, device=self.device, jit=False)
        for name, param in clip_model.named_parameters():
            param.requires_grad_(False)
        self.clip = clip_model

        self.encode_image = self.encode_image_mrn
        self.patch_size = 32
        assert self.patch_size == cfg.INPUT.PAD_DIVISOR, "Patch_size should equal to pad_divisor!"

        self.use_vpa = cfg.MODEL.VIS_POS_ADAPTER.ENABLED
        self.embed_dim = self.clip.visual.output_dim 
        
        self.use_itm = cfg.MODEL.USE_ITM
        self.itm_weight = cfg.MODEL.ITM_WEIGHT

        if self.use_itm:
            self.itm_head = nn.Linear(self.embed_dim * 2, 2)

        if self.use_vpa:
            self.vpa = VPAdapter(
                self.clip.visual.attnpool.positional_embedding.shape[-1], 
                cfg.MODEL.VIS_POS_ADAPTER.REDUCTION, 
            )

    def resize_vis_pos_embed(self, pos_embed_checkpoint, image_size):
        new_size = (image_size[0] // self.patch_size, image_size[1] // self.patch_size)
        embedding_size = pos_embed_checkpoint.shape[-1]
        num_extra_tokens = 1
        orig_size = int((pos_embed_checkpoint.shape[-2] - num_extra_tokens) ** 0.5)
        if (orig_size, orig_size) != new_size:
            extra_tokens = pos_embed_checkpoint[:num_extra_tokens]
            pos_tokens = pos_embed_checkpoint[num_extra_tokens:]
            pos_tokens = pos_tokens.reshape(1, orig_size, orig_size, embedding_size).permute(0, 3, 1, 2)
            pos_tokens = torch.nn.functional.interpolate(
                pos_tokens, size=new_size, mode='bicubic', align_corners=False)
            pos_tokens = pos_tokens.permute(0, 2, 3, 1).flatten(0, 2)
            new_pos_embed = torch.cat((extra_tokens, pos_tokens), dim=0)
            return new_pos_embed
        else:
            return pos_embed_checkpoint

    def encode_text(self, text, normalize: bool = False, return_full_features: bool = False):
        x = self.clip.token_embedding(text).type(self.clip.dtype)
        x = x + self.clip.positional_embedding.type(self.clip.dtype)
        x = x.permute(1, 0, 2)  # NLD -> LND
        x = self.clip.transformer(x)
        x = x.permute(1, 0, 2)  # LND -> NLD
        x = self.clip.ln_final(x).type(self.clip.dtype)
        x = x @ self.clip.text_projection
        pooled = x[torch.arange(x.shape[0], device=x.device), text.argmax(dim=-1)]

        if return_full_features:
            x_p = F.normalize(pooled, dim=-1) if normalize else pooled
            x = F.normalize(x, dim=-1) if normalize else x
            x = torch.cat([x_p.unsqueeze(1), x], dim=1)
            return x_p, x
        else:
            pooled = F.normalize(pooled, dim=-1) if normalize else pooled
            return pooled
            
    def encode_image_mrn(self, image, normalize=False, return_full_features: bool = False):
        positional_embedding = self.clip.visual.attnpool.positional_embedding           
        positional_embedding = self.resize_vis_pos_embed(positional_embedding, image.size()[-2:])

        def stem(x):
            x = self.clip.visual.relu1(self.clip.visual.bn1(self.clip.visual.conv1(x)))
            x = self.clip.visual.relu2(self.clip.visual.bn2(self.clip.visual.conv2(x)))
            x = self.clip.visual.relu3(self.clip.visual.bn3(self.clip.visual.conv3(x)))
            x = self.clip.visual.avgpool(x)
            return x
        
        x = stem(image.type(self.clip.dtype))
        x = self.clip.visual.layer1(x)  # (bs,256,56,56)
        x = self.clip.visual.layer2(x)  # (bs,512,28,28)
        x = self.clip.visual.layer3(x)  # (bs,1024,14,14)
        x = self.clip.visual.layer4(x)  # (bs,2048,7,7)

        x = x.flatten(start_dim=2).permute(2, 0, 1)  # NCHW -> (HW)NC (49,bs,2048)
        x = torch.cat([x.mean(dim=0, keepdim=True), x], dim=0)  # (HW+1)NC (50,bs,2048)
        x = x + positional_embedding[:, None, :].to(x.dtype)  # (HW+1)NC (50,bs,2048)

        if self.use_vpa:
            x = self.vpa(x)
        x_p, _ = F.multi_head_attention_forward(
            query=x[:1], key=x, value=x,
            embed_dim_to_check=x.shape[-1],
            num_heads=self.clip.visual.attnpool.num_heads,
            q_proj_weight=self.clip.visual.attnpool.q_proj.weight,
            k_proj_weight=self.clip.visual.attnpool.k_proj.weight,
            v_proj_weight=self.clip.visual.attnpool.v_proj.weight,
            in_proj_weight=None,
            in_proj_bias=torch.cat([self.clip.visual.attnpool.q_proj.bias, 
                                    self.clip.visual.attnpool.k_proj.bias,
                                    self.clip.visual.attnpool.v_proj.bias]),
            bias_k=None,
            bias_v=None,
            add_zero_attn=False,
            dropout_p=0,
            out_proj_weight=self.clip.visual.attnpool.c_proj.weight,
            out_proj_bias=self.clip.visual.attnpool.c_proj.bias,
            use_separate_proj_weight=True,
            training=False,  # change
            need_weights=False
        )  # (1,bs,1024)
        x_p = x_p.squeeze(0)
        x_p = F.normalize(x_p, dim=-1) if normalize else x_p
        if return_full_features:
            x = F.linear(x, self.clip.visual.attnpool.v_proj.weight, self.clip.visual.attnpool.v_proj.bias)
            x = F.linear(x, self.clip.visual.attnpool.c_proj.weight, self.clip.visual.attnpool.c_proj.bias)
            x = x.transpose(0, 1)  # (64, 401, 1024)
            x = F.normalize(x, dim=-1) if normalize else x
            x = torch.cat([x_p.unsqueeze(1), x], dim=1)
            return x_p, x
        else:
            return x_p
        
    def itm_forward(self, v, l):
        def pfa(q, kv):
            q, kv = q[:, :1], kv[:, 1:]
            attn_weights = self.clip.logit_scale.exp() * torch.bmm(
                F.normalize(q, dim=-1), F.normalize(kv, dim=-1).transpose(1, 2))
            attn_weights = F.softmax(attn_weights, dim=-1)
            out = q + torch.bmm(attn_weights, kv)
            return out.squeeze(1), attn_weights

        v_embeds, attn_weights = pfa(v, l)
        l_embeds, attn_weights = pfa(l, v)
        vl_embeds = torch.cat([v_embeds, l_embeds], dim=-1)
        vl_outputs = self.itm_head(vl_embeds)
        return vl_outputs, attn_weights

    def forward(self, batch):
        images, texts = batch['image'], batch['text']
        y_trues = batch['label']
        bs = images.size(0)
        if self.use_itm:
            image_embeds, image_feats = self.encode_image(images, return_full_features=True)
            text_embeds, text_feats = self.encode_text(texts, return_full_features=True)
        else:
            image_embeds = self.encode_image(images, normalize=False)
            text_embeds = self.encode_text(texts, normalize=False)
              
        losses = {}
        image_embeds = F.normalize(image_embeds, dim=-1)
        text_embeds = F.normalize(text_embeds, dim=-1)
        image_logits = self.clip.logit_scale.exp() * image_embeds @ text_embeds.T
        text_logits = image_logits.T
        labels = torch.arange(len(images), dtype=torch.long, device=self.device)
        image_logits_org = image_logits.clone().detach()
        text_logits_org = text_logits.clone().detach()
        loss_itc = (F.cross_entropy(image_logits, labels) + F.cross_entropy(text_logits, labels)) / 2
        losses.update(loss_itc=loss_itc)

        if self.use_itm:
            with torch.no_grad():
                mask_itm = y_trues.bool()
                image_logits_org.masked_fill_(mask_itm.T, -torch.inf)
                text_logits_org.masked_fill_(mask_itm, -torch.inf)
                weights_i2t = F.softmax(image_logits_org, dim=1)
                weights_t2i = F.softmax(text_logits_org, dim=1)

            image_feats_neg = []    
            for b in range(bs):
                neg_idx = torch.multinomial(weights_t2i[b], 1).item()
                image_feats_neg.append(image_feats[neg_idx])
            image_feats_neg = torch.stack(image_feats_neg, dim=0)   

            text_feats_neg = []
            for b in range(bs):
                neg_idx = torch.multinomial(weights_i2t[b], 1).item()
                text_feats_neg.append(text_feats[neg_idx])
            text_feats_neg = torch.stack(text_feats_neg, dim=0) 

            image_feats_all = torch.cat([image_feats, image_feats_neg, image_feats], dim=0)
            text_feats_all = torch.cat([text_feats, text_feats, text_feats_neg], dim=0)
  
            vl_output, _ = self.itm_forward(image_feats_all, text_feats_all)
            itm_labels = torch.cat([torch.ones(bs, dtype=torch.long),
                                    torch.zeros(2 * bs, dtype=torch.long)], dim=0).to(images.device)
            loss_itm = F.cross_entropy(vl_output, itm_labels)
            losses.update(loss_itm=loss_itm * self.itm_weight)
        return losses
    