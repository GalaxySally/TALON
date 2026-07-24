"""TALON Stage 1 pretraining and Stage 2 report-generation models."""

import json
import hashlib
import math
import time
import os
import numpy as np
import torchmetrics
from typing import Dict, List, Optional
import torch
from torch import nn
import transformers
import torch.nn.functional as F
import pytorch_lightning as pl

from transformers import (
    AutoModel, AutoConfig, AutoTokenizer,
    get_linear_schedule_with_warmup
)

import re
from models.components import ProjectionHead, get_extended_attention_mask
from models.bert_model import BertCrossLayer
from tools.metrics.clinical_metrics import F1CheXbertMetrics, RadGraphMetrics
from tools.metrics.coco import COCOCaptionMetrics
from tools.metrics.report_logger import ReportLogger

import torch.distributed as dist
import torch.distributed.nn.functional as distNNF

def ddp_is_initialized():
    return dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1

def all_gather_with_grad(x: torch.Tensor) -> torch.Tensor:
    if not ddp_is_initialized(): return x
    gathered = distNNF.all_gather(x)
    return torch.cat(gathered, dim=0)

def all_gather_long(x: torch.Tensor) -> torch.Tensor:
    """Gather LongTensor labels/ids across ranks (no grad needed)."""
    if not ddp_is_initialized():
        return x
    # use plain all_gather for non-grad tensors
    world_size = dist.get_world_size()
    tensor_list = [torch.empty_like(x) for _ in range(world_size)]
    dist.all_gather(tensor_list, x)
    return torch.cat(tensor_list, dim=0)

def get_time_bucket_id(days):
    """Map elapsed days to one of 13 learned temporal buckets."""
    if days is None or days < 0: return 0
    if days == 0: return 1
    if days <= 1: return 2
    if days <= 3: return 3
    if days <= 7: return 4
    if days <= 14: return 5
    if days <= 30: return 6
    if days <= 90: return 7
    if days <= 180: return 8
    if days <= 365: return 9
    if days <= 730: return 10
    if days <= 1825: return 11
    return 12


def get_dctfm_indication_query(indication_embedding, disable_indication):
    """Return the optional DCTFM query without affecting later text fusion."""
    if disable_indication not in ('yes', 'no'):
        raise ValueError("disable_indication must be 'yes' or 'no'.")
    return None if disable_indication == 'yes' else indication_embedding


def get_channel_mixing_weights(gate, pure_chg=False, pure_sim=False):
    """Return gate-free weights for strict single-channel controls."""
    if pure_chg and pure_sim:
        raise ValueError("pure_chg and pure_sim are mutually exclusive")
    if pure_chg:
        return torch.ones_like(gate), torch.zeros_like(gate)
    if pure_sim:
        return torch.zeros_like(gate), torch.ones_like(gate)
    return gate, 1.0 - gate


def _sample_intervention_seed(sample_key, base_seed):
    digest = hashlib.sha256(f"{base_seed}:{sample_key}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], byteorder="big", signed=False) % (2**63 - 1)


def apply_alpha_intervention(
    alpha_final,
    alpha_sim,
    alpha_chg,
    history_padding_mask,
    mode="learned",
    sample_keys=None,
    seed=1219,
):
    """Apply the same causal intervention to every history-weight tensor.

    ``history_padding_mask`` uses ``True`` for missing priors. Rows without a
    valid prior remain all zero. Permutation preserves each learned weight
    distribution while breaking its assignment to a specific prior.
    """
    if mode == "learned":
        return alpha_final, alpha_sim, alpha_chg

    if mode not in {"uniform", "most_recent", "permuted"}:
        raise ValueError(f"Unsupported alpha intervention: {mode}")

    valid_mask = ~history_padding_mask.bool()
    valid_count = valid_mask.sum(dim=1, keepdim=True)
    uniform = valid_mask.to(alpha_final.dtype) / valid_count.clamp(min=1)
    uniform = torch.where(valid_count > 0, uniform, torch.zeros_like(uniform))

    if mode == "uniform":
        return uniform, uniform.clone(), uniform.clone()

    if mode == "most_recent":
        recent = torch.zeros_like(uniform)
        rows_with_history = valid_count.squeeze(1) > 0
        if rows_with_history.any():
            first_valid = valid_mask.to(torch.int64).argmax(dim=1)
            recent[rows_with_history, first_valid[rows_with_history]] = 1.0
        return recent, recent.clone(), recent.clone()

    outputs = [tensor.clone() for tensor in (alpha_final, alpha_sim, alpha_chg)]
    batch_size = alpha_final.shape[0]
    if sample_keys is None:
        sample_keys = list(range(batch_size))

    for row in range(batch_size):
        valid_indices = torch.nonzero(valid_mask[row], as_tuple=False).flatten()
        if valid_indices.numel() <= 1:
            continue
        generator = torch.Generator(device="cpu")
        generator.manual_seed(_sample_intervention_seed(sample_keys[row], seed))
        permutation = torch.randperm(valid_indices.numel(), generator=generator)
        source_indices = valid_indices[permutation.to(valid_indices.device)]
        for output, source in zip(outputs, (alpha_final, alpha_sim, alpha_chg)):
            output[row, valid_indices] = source[row, source_indices]

    return tuple(outputs)


def aggregate_history_baseline(
    current_features,
    aligned_history,
    history_padding_mask,
    alpha_final,
    mode,
    shared_gain=None,
):
    """Return a non-dual history baseline for controlled ablations."""
    valid = (~history_padding_mask).to(current_features.dtype)
    if mode == "mean":
        weights = valid / valid.sum(dim=1, keepdim=True).clamp(min=1)
    elif mode == "shared":
        weights = alpha_final * valid
        weights = weights / weights.sum(dim=1, keepdim=True).clamp(min=1e-9)
    else:
        raise ValueError(f"Unsupported history fusion baseline: {mode}")

    history_summary = torch.sum(aligned_history * weights[:, :, None, None], dim=1)
    if shared_gain is not None:
        history_summary = shared_gain * history_summary
    return current_features + history_summary, weights


class SharedHistorySelector(nn.Module):
    """Single visual attention stream used as a controlled history baseline."""

    def __init__(self, hidden_size, num_heads=8):
        super().__init__()
        if hidden_size % num_heads != 0:
            raise ValueError("hidden_size must be divisible by num_heads")
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.q_proj = nn.Linear(hidden_size, hidden_size)
        self.k_proj = nn.Linear(hidden_size, hidden_size)

    def forward(self, current_feat, history_feats, history_mask=None):
        batch_size, num_history, _ = history_feats.shape
        query = self.q_proj(current_feat.squeeze(1)).view(
            batch_size, self.num_heads, self.head_dim
        )
        keys = self.k_proj(history_feats).view(
            batch_size, num_history, self.num_heads, self.head_dim
        )
        logits = torch.einsum("bhd,bnhd->bhn", query, keys) / math.sqrt(self.head_dim)
        if history_mask is not None:
            logits = logits.masked_fill(
                history_mask[:, None, :], torch.finfo(logits.dtype).min
            )
        return torch.softmax(logits, dim=-1).mean(dim=1)


class DualChannelHistorySelector(nn.Module):
    """Compute prior-wise similarity and change relevance distributions."""

    def __init__(self, hidden_size, num_heads=8, pure_chg=False, pure_sim=False):
        super().__init__()
        if pure_chg and pure_sim:
            raise ValueError("pure_chg and pure_sim are mutually exclusive")
        if hidden_size % num_heads != 0:
            raise ValueError("hidden_size must be divisible by num_heads")
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.pure_chg = pure_chg
        self.pure_sim = pure_sim
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 3.0))

        self.sim_q_proj = nn.Linear(hidden_size, hidden_size)
        self.sim_k_proj = nn.Linear(hidden_size, hidden_size)

        self.change_q_proj_img = nn.Linear(hidden_size, hidden_size)
        self.change_q_proj_txt = nn.Linear(hidden_size, hidden_size)
        self.change_k_proj = nn.Linear(hidden_size, hidden_size)
        self.change_norm_q = nn.LayerNorm(hidden_size)

        self.gate_norm = nn.LayerNorm(hidden_size * 2)

        self.channel_gate_mlp = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size // 2),
            nn.ReLU(),
            nn.Linear(hidden_size // 2, 1),
            nn.Sigmoid()
        )
        nn.init.zeros_(self.channel_gate_mlp[2].weight)
        nn.init.zeros_(self.channel_gate_mlp[2].bias)


    def forward(self, current_feat, history_feats, history_mask=None, indication_query=None, valid_mask=None):
        batch_size = current_feat.shape[0]
        N = history_feats.shape[1]

        shared_attn_mask = None
        if history_mask is not None:
            shared_attn_mask = history_mask.unsqueeze(1).unsqueeze(2).expand(-1, self.num_heads, 1, -1)

        # Similarity channel
        q_s = self.sim_q_proj(current_feat)
        k_s = self.sim_k_proj(history_feats)

        q_s = q_s.view(batch_size, 1, self.num_heads, self.head_dim).transpose(1, 2)
        k_s = k_s.view(batch_size, N, self.num_heads, self.head_dim).transpose(1, 2)

        attn_scores_s = torch.matmul(q_s, k_s.transpose(-1, -2)) / math.sqrt(self.head_dim)
        attn_scores_s = attn_scores_s * self.logit_scale.exp()

        if shared_attn_mask is not None:
            attn_scores_s = attn_scores_s.masked_fill(shared_attn_mask, -torch.inf)

        alpha_sim_raw = F.softmax(attn_scores_s, dim=-1).nan_to_num(nan=0.0)


        alpha_sim = alpha_sim_raw.mean(dim=1).squeeze(1)

        # Change channel
        q_img = self.change_q_proj_img(current_feat)
        q_img_norm = self.change_norm_q(q_img)

        if indication_query is not None:
            q_txt = self.change_q_proj_txt(indication_query)
            if valid_mask is not None:
                valid_mask_exp = valid_mask.view(-1, 1, 1).expand_as(q_txt)
                q_txt = torch.where(valid_mask_exp, q_txt, torch.zeros_like(q_txt))
            q_c_norm = q_img_norm + q_txt
        else:
            q_c_norm = q_img_norm

        query_source = q_c_norm

        q_c = q_c_norm.view(batch_size, 1, self.num_heads, self.head_dim).transpose(1, 2)
        k_c_hist = self.change_k_proj(history_feats)

        k_c_hist = k_c_hist.view(batch_size, N, self.num_heads, self.head_dim).transpose(1, 2)

        score_change = torch.matmul(q_c, k_c_hist.transpose(-1, -2)) / math.sqrt(self.head_dim)
        score_final_chg = score_change * self.logit_scale.exp()

        if shared_attn_mask is not None:
            score_final_chg = score_final_chg.masked_fill(shared_attn_mask, -torch.inf)

        alpha_chg_raw = F.softmax(score_final_chg, dim=-1).nan_to_num(nan=0.0)


        alpha_chg = alpha_chg_raw.mean(dim=1).squeeze(1)

        # Prior-specific channel gate
        query_expanded = query_source.expand(-1, N, -1)
        gate_input = torch.cat([query_expanded, history_feats], dim=-1)
        gate_input_norm = self.gate_norm(gate_input)

        g = self.channel_gate_mlp(gate_input_norm).squeeze(-1)

        if self.pure_chg:
            alpha_final_unmasked = alpha_chg
        elif self.pure_sim:
            alpha_final_unmasked = alpha_sim
        else:
            alpha_final_unmasked = g * alpha_chg + (1 - g) * alpha_sim

        if history_mask is not None:
            valid_hist_mask = ~history_mask
            alpha_final_unmasked = alpha_final_unmasked * valid_hist_mask

        alpha_final = alpha_final_unmasked / alpha_final_unmasked.sum(dim=1, keepdim=True).clamp(min=1e-9)

        return alpha_final.unsqueeze(1), g, alpha_sim, alpha_chg


class ChannelAttention(nn.Module):
    def __init__(self, in_planes, ratio=16):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

        mid_planes = max(1, in_planes // ratio)

        self.fc = nn.Sequential(
            nn.Conv2d(in_planes, mid_planes, 1, bias=False),
            nn.ReLU(),
            nn.Conv2d(mid_planes, in_planes, 1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        out = avg_out + max_out
        return self.sigmoid(out)


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        self.conv1 = nn.Conv2d(2, 1, kernel_size, padding=kernel_size//2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x = torch.cat([avg_out, max_out], dim=1)
        x = self.conv1(x)
        return self.sigmoid(x)

class CBAM(nn.Module):
    def __init__(self, channel=4, ratio=16, kernel_size=7):
        super(CBAM, self).__init__()
        self.ca = ChannelAttention(channel, ratio)
        self.sa = SpatialAttention(kernel_size)

    def forward(self, x, return_attn=False):
        x = x * self.ca(x)
        sa_map = self.sa(x)
        x = x * sa_map
        if return_attn:
            return x, sa_map
        return x


class LayerwiseFusion(nn.Module):
    def __init__(self, num_layers=3, embed_dim=768) -> None:
        super().__init__()
        self.cbam = CBAM(channel=num_layers, ratio=1)
        self.projection = nn.Sequential(
            nn.Conv2d(num_layers, num_layers // 2 + 1, kernel_size=1),
            nn.BatchNorm2d(num_layers // 2 + 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(num_layers // 2 + 1, num_layers, kernel_size=1),
        )

    def forward(self, x, return_attn=False):
        if return_attn:
            x, sa_map = self.cbam(x, return_attn=True)
            return self.projection(x), sa_map
        x = self.cbam(x)
        return self.projection(x)



class Pretrain(pl.LightningModule):
    """Stage 1 longitudinal image-report contrastive training module."""

    def __init__(
            self,
            args: Dict,
            tokenizer: AutoTokenizer,
            cxr_tokenizer: AutoTokenizer,
            logger,
            **kwargs,
    ):
        super().__init__()
        self.save_hyperparameters(ignore=['tokenizer', 'cxr_tokenizer', 'logger'])
        self.args = args
        self.abl_dual = args.get('abl_dual', 'both')
        self.pure_chg = args.get('pure_chg', 'no') == 'yes'
        self.pure_sim = args.get('pure_sim', 'no') == 'yes'
        self.abl_chg_no_indication = args.get('abl_chg_no_indication', 'no')
        if int(os.environ.get('LOCAL_RANK', '0')) == 0:
            state = 'DISABLED' if self.abl_chg_no_indication == 'yes' else 'ENABLED'
            print(f"[Config] Stage 1 DCTFM indication query: {state}")
        self.tokenizer = tokenizer
        self.cxr_tokenizer = cxr_tokenizer
        self.mylog = logger

        self.train_loss_metric = nn.ModuleDict({
            'loss': torchmetrics.MeanMetric(),
            'instance_loss': torchmetrics.MeanMetric(),
            'instance_loss_st': torchmetrics.MeanMetric(),
            'instance_loss_cur': torchmetrics.MeanMetric(),
            'loss_ind_img': torchmetrics.MeanMetric(),
            'alpha_entropy': torchmetrics.MeanMetric(),
            'avg_alpha_h1': torchmetrics.MeanMetric(),
            'train_gate_mean': torchmetrics.MeanMetric(),
            'ent_weight': torchmetrics.MeanMetric(),
            'gamma_chg': torchmetrics.MeanMetric(),
            'gamma_sim': torchmetrics.MeanMetric()
        })
        self.val_loss_metric = nn.ModuleDict({
            'loss': torchmetrics.MeanMetric(),
            'instance_loss': torchmetrics.MeanMetric(),
            'instance_loss_st': torchmetrics.MeanMetric(),
            'instance_loss_cur': torchmetrics.MeanMetric(),
            'loss_ind_img': torchmetrics.MeanMetric(),
            'alpha_entropy': torchmetrics.MeanMetric(),
            'avg_alpha_h1': torchmetrics.MeanMetric(),
            'val_gate_mean': torchmetrics.MeanMetric()
        })
        self.val_min_losses = {
            "loss": float('inf'),
            "epoch": -1
        }

        self.image_encoder = AutoModel.from_pretrained(args['rad_dino_path'])
        image_dim = self.image_encoder.config.hidden_size
        self.image_encoder.eval()
        if hasattr(self.image_encoder, 'gradient_checkpointing_disable'):
            self.image_encoder.gradient_checkpointing_disable()
        self.image_encoder.config.use_cache = False


        for param in self.image_encoder.parameters(): param.requires_grad = False

        self.text_encoder = self.build_text_encoder()
        text_dim = self.text_encoder.config.hidden_size
        self.text_encoder.train()
        for param in self.text_encoder.parameters(): param.requires_grad = True


        hidden_size = args['hidden_size']

        self.delta_proj = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.GELU(),
            nn.Linear(hidden_size, hidden_size)
        )

        self.stable_proj = nn.Sequential(
            nn.Linear(hidden_size * 3, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.GELU(),
            nn.Linear(hidden_size, hidden_size)
        )

        self.change_cross_attn = nn.MultiheadAttention(
            embed_dim=hidden_size,
            num_heads=8,
            batch_first=True,
            dropout=0.1
        )
        self.change_attn_ln = nn.LayerNorm(hidden_size)

        self.gamma_chg = nn.Parameter(torch.zeros(1))
        self.gamma_sim = nn.Parameter(torch.zeros(1))

        self.time_sum = 0.0
        self.test_sample_count = 0
        # Common Adapter & Projections
        self.common_adapter = nn.Linear(image_dim, args['hidden_size'])
        self.common_act = nn.GELU()
        self.common_ln = nn.LayerNorm(args['hidden_size'])

        self.img_proj_static = ProjectionHead(args['hidden_size'], args['hidden_size'] * 2, args['hidden_size'])
        self.img_proj_dynamic = ProjectionHead(args['hidden_size'], args['hidden_size'] * 2, args['hidden_size'])
        self.text_projection = ProjectionHead(text_dim, args['hidden_size'] * 2, args['hidden_size'])
        self.ind_projection = ProjectionHead(text_dim, args['hidden_size'] * 2, args['hidden_size'])

        self.ln_1 = nn.LayerNorm(image_dim)
        self.ln_2 = nn.LayerNorm(args['hidden_size'])

        with open(args['view_position_embed'], encoding="utf-8") as view_file:
            self.vp2id = json.load(view_file)
        self.vp_pos_embed = nn.Parameter(torch.randn(len(self.vp2id), 1, image_dim), requires_grad=True)
        self.temp_pos_embed = nn.Parameter(torch.randn(self.args.get('max_history', 5) + 1, 1, args['hidden_size']) * 0.02, requires_grad=True)

        self.null_history_embed = nn.Parameter(torch.randn(1, args['hidden_size']) * 0.02)
        self.num_time_buckets = 13
        self.time_bucket_embed = nn.Embedding(self.num_time_buckets, args['hidden_size'])
        nn.init.normal_(self.time_bucket_embed.weight, std=0.02)

        dropout_val = args.get('dropout', 0.1)
        self.layer_fusion = LayerwiseFusion(num_layers=3)
        self.align_attn = nn.MultiheadAttention(embed_dim=args['hidden_size'], num_heads=args.get('num_heads', 8), batch_first=True)
        self.history_selector = DualChannelHistorySelector(
            args['hidden_size'],
            num_heads=args.get('num_heads', 8),
            pure_chg=self.pure_chg,
            pure_sim=self.pure_sim,
        )
        history_fusion_mode = args.get('history_fusion_mode', 'dual')
        if history_fusion_mode == 'shared':
            self.shared_history_selector = SharedHistorySelector(
                args['hidden_size'], num_heads=args.get('num_heads', 8)
            )
        if history_fusion_mode in ('mean', 'shared'):
            self.gamma_shared = nn.Parameter(torch.zeros(1))
            inactive_dual_modules = [
                self.history_selector,
                self.delta_proj,
                self.stable_proj,
                self.change_cross_attn,
                self.change_attn_ln,
            ]
            for module in inactive_dual_modules:
                for parameter in module.parameters():
                    parameter.requires_grad = False
            self.gamma_chg.requires_grad = False
            self.gamma_sim.requires_grad = False

    def train(self, mode=True):
        """Keep the frozen image encoder in evaluation mode."""
        super().train(mode)
        if hasattr(self, 'image_encoder') and self.image_encoder is not None:
            self.image_encoder.eval()
        return self

    def build_text_encoder(self):
        enc_config = AutoConfig.from_pretrained(self.args['cxr_bert_path'], trust_remote_code=True)
        enc_config.vocab_size = len(self.cxr_tokenizer)
        enc_config.eos_token_id = self.cxr_tokenizer.eos_token_id
        enc_config.bos_token_id = self.cxr_tokenizer.bos_token_id
        enc_config.pad_token_id = self.cxr_tokenizer.pad_token_id
        enc_config.num_hidden_layers = self.args['text_encoder_num_layers']

        target_max_len = self.args.get('max_history_len', 512)
        enc_config.max_length = target_max_len

        if hasattr(enc_config, 'max_position_embeddings') and enc_config.max_position_embeddings < target_max_len:
            enc_config.max_position_embeddings = target_max_len

        return AutoModel.from_pretrained(
            self.args['cxr_bert_path'],
            config=enc_config,
            ignore_mismatched_sizes=True,
            trust_remote_code=True
        )


    def configure_optimizers(self):
        wd = self.args.get('weight_decay', 0.05)
        lr_base = self.args['pt_lr']
        lr_head = 1e-4

        gate_lr = lr_head * 10.0

        self.mylog.info(f"[Optimizer] BERT LR: {lr_base}, Head LR: {lr_head}")
        self.mylog.info(f"[Optimizer] Temporal gain LR: {gate_lr}")

        text_encoder_params = []
        head_params = []
        turbo_gate_params = []

        turbo_gate_keywords = ["gamma_chg", "gamma_sim", "gamma_shared"]

        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue

            is_turbo_gate = any(tg in name for tg in turbo_gate_keywords)
            if is_turbo_gate:
                turbo_gate_params.append(param)
                continue

            if 'text_encoder' in name:
                text_encoder_params.append(param)
            else:
                head_params.append(param)

        optimizer_groups = [
            {'params': text_encoder_params, 'lr': lr_base, 'weight_decay': wd},
            {'params': head_params,         'lr': lr_head, 'weight_decay': wd},
            {'params': turbo_gate_params,   'lr': gate_lr, 'weight_decay': 0.0}
        ]

        optimizer = torch.optim.AdamW(optimizer_groups)

        num_training_steps = self.trainer.estimated_stepping_batches
        num_warmup_steps = int(num_training_steps * 0.05)

        self.mylog.info(f"Pretrain Warmup Steps: {num_warmup_steps}")

        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=num_warmup_steps,
            num_training_steps=num_training_steps
        )

        return {
            "optimizer": optimizer,
            'lr_scheduler': {
                'scheduler': scheduler,
                'interval': 'step',
                'frequency': 1
            }
        }

    def tokenization(self, text, pair_text=None, device=None, max_len=None):
        if max_len is None:
            max_len = 200 if pair_text else self.args.get('max_ffs_length', 150)

        inputs = self.cxr_tokenizer(text, padding=True, return_tensors='pt',
                                    max_length=max_len, truncation=True,
                                    add_special_tokens=False)

        inputs = {k: v.to(device) for k, v in inputs.items()}
        return inputs


    def global_alignment_loss(self, global_image_embed, global_text_embed, ids_img, ids_text):
        """
        Calculates global alignment loss (InfoNCE style) with Label Smoothing.
        Args:
            global_image_embed: Tensor(N_imgs, D)
            global_text_embed: Tensor(B, D)
            ids_img: np.array(N_imgs,) - Mapping IDs (Usually Study ID or Batch Index)
            ids_text: np.array(B,) - Mapping IDs (Usually Study ID or Batch Index)
        """
        # Normalize features
        global_image_embed = F.normalize(global_image_embed, dim=-1, p=2)
        global_text_embed = F.normalize(global_text_embed, dim=-1, p=2)

        labels_np = (ids_img.reshape(-1, 1) == ids_text.reshape(1, -1)).astype(float)
        labels = torch.as_tensor(labels_np, dtype=torch.float32, device=global_image_embed.device)

        # Normalize targets per image (handle multiple views per sample)
        # Shape: (N_imgs, B), Sums to 1 over dim 1
        labels_img_norm = labels / labels.sum(1, keepdim=True).clamp(min=1e-9)

        # Normalize targets per text (usually just one text per sample, so denominator is 1)
        # Shape: (N_imgs, B), Sums to 1 over dim 0
        labels_text_norm = labels / labels.sum(0, keepdim=True).clamp(min=1e-9)

        smoothing = self.args.get('label_smoothing', 0.0)

        if smoothing > 0.0:
            n_classes_img = labels_img_norm.shape[1]
            labels_img_norm = labels_img_norm * (1.0 - smoothing) + (smoothing / n_classes_img)

            n_classes_txt = labels_text_norm.shape[0]
            labels_text_norm = labels_text_norm * (1.0 - smoothing) + (smoothing / n_classes_txt)

        temp = self.args.get('temp', 0.5)

        # --- Image-to-Text similarity and loss ---
        sim_i2t = global_image_embed @ global_text_embed.t() / temp

        loss_matrix_i2t = labels_img_norm * F.log_softmax(sim_i2t.float(), dim=1)
        loss_i2t = - (loss_matrix_i2t.nan_to_num(nan=0.0, neginf=0.0)).sum(1).mean()

        # --- Text-to-Image similarity and loss ---
        sim_t2i = global_text_embed @ global_image_embed.t() / temp

        loss_matrix_t2i = labels_text_norm.t() * F.log_softmax(sim_t2i.float(), dim=1)
        loss_t2i = - (loss_matrix_t2i.nan_to_num(nan=0.0, neginf=0.0)).sum(1).mean()

        global_instance_loss = (loss_i2t + loss_t2i) / 2.0

        graph_connection_trick = (self.img_proj_static.head[0].weight.sum() * 0.0)
        global_instance_loss = global_instance_loss + graph_connection_trick

        return global_instance_loss


    def encoder_forward(self, images, inputs, view_positions):
        with torch.no_grad():
            outputs = self.image_encoder(images, output_hidden_states=True)
        hidden_states = outputs.hidden_states

        layer_6 = hidden_states[6]
        layer_9 = hidden_states[9]
        layer_12 = outputs.last_hidden_state

        cls_token = layer_12[:, 0:1, :]
        patch_6 = layer_6[:, 1:, :]
        patch_9 = layer_9[:, 1:, :]
        patch_12 = layer_12[:, 1:, :]

        B_img, N_patch, D_emb = patch_6.shape
        H = W = int(math.sqrt(N_patch))

        patch_6_2d = patch_6.transpose(1, 2).reshape(B_img, D_emb, H, W)
        patch_9_2d = patch_9.transpose(1, 2).reshape(B_img, D_emb, H, W)
        patch_12_2d = patch_12.transpose(1, 2).reshape(B_img, D_emb, H, W)

        spatial_map_6 = patch_6_2d.mean(dim=1, keepdim=True)
        spatial_map_9 = patch_9_2d.mean(dim=1, keepdim=True)
        spatial_map_12 = patch_12_2d.mean(dim=1, keepdim=True)

        stacked_maps = torch.cat([spatial_map_6, spatial_map_9, spatial_map_12], dim=1)

        if getattr(self, '_collect_spatial', False):
            fusion_weights, sa_map = self.layer_fusion(stacked_maps, return_attn=True)
            self._last_sa_map = sa_map.detach().cpu()
        else:
            fusion_weights = self.layer_fusion(stacked_maps)
        fusion_weights = fusion_weights.view(B_img, 3, N_patch, 1)
        fusion_weights = torch.softmax(fusion_weights, dim=1)

        w_6, w_9, w_12 = fusion_weights.unbind(dim=1)

        fused_patches = patch_6 * w_6 + patch_9 * w_9 + patch_12 * w_12

        image_embed = torch.cat([cls_token, fused_patches], dim=1)
        valid_view_positions = [vp.split('_')[0] for vp in view_positions]
        image_pos_embed = []
        unknown_id = self.vp2id.get("UNKNOWN", 4)
        for vp in valid_view_positions:
            view_id = self.vp2id.get(vp, unknown_id)
            image_pos_embed.append(self.vp_pos_embed[view_id])

        image_pos_embed = torch.stack(image_pos_embed, dim=0)

        image_embed = image_pos_embed + image_embed
        image_embed = self.ln_1(image_embed)

        text_embed_outputs = self.text_encoder(**inputs)
        cls_token_embed = text_embed_outputs.last_hidden_state[:, 0, :].unsqueeze(dim=1)
        text_embed = torch.cat([cls_token_embed, text_embed_outputs.last_hidden_state], dim=1)
        text_embed = self.text_projection(text_embed)

        return image_embed, text_embed

    def forward(
        self,
        images_tensor,
        reports_ffs,
        patient_ids_array,
        batch_view_positions,
        study_ids,
        batch_indications=None,
        batch_sample_pids=None,
        batch_historical_delta_t=None,
        batch_study_ids=None,
        batch_image_sample_indices=None,
        batch_image_history_indices=None,
        batch_image_valid_mask=None,
    ):
        """Encode and fuse the current study with a variable-length prior history."""

        global_rank = getattr(self, 'global_rank', 0)
        if dist.is_available() and dist.is_initialized():
            global_rank = dist.get_rank()

        device = images_tensor.device
        batch_size = len(reports_ffs)
        max_history = self.args.get('max_history', 5)

        is_empty_batch = (batch_size == 0)
        if is_empty_batch:
            target_bs = self.args['batch_size']
            dummy_shape = list(images_tensor.shape)
            dummy_shape[0] = target_bs

            images_tensor = torch.zeros(dummy_shape, device=device, dtype=torch.float32)
            reports_ffs = [""] * target_bs
            patient_ids_array = -1 * (np.arange(target_bs, dtype=int) + 1)
            if isinstance(study_ids, torch.Tensor):
                study_ids = torch.zeros(target_bs, device=device, dtype=study_ids.dtype)
            else:
                study_ids = np.zeros(target_bs, dtype=int)

            batch_view_positions = ["PA"] * target_bs
            batch_size = target_bs
            if batch_sample_pids is None or len(batch_sample_pids) == 0:
                batch_sample_pids = patient_ids_array
            batch_image_sample_indices = torch.arange(target_bs, device=device)
            batch_image_history_indices = torch.zeros(target_bs, dtype=torch.long, device=device)
            batch_image_valid_mask = torch.ones(target_bs, dtype=torch.bool, device=device)

        report_inputs = self.tokenization(reports_ffs, device=device)
        image_embed_raw, text_embed_proj = self.encoder_forward(images_tensor, report_inputs, batch_view_positions)

        txt_cls = text_embed_proj[:, 0, :]

        shared_features = self.common_adapter(image_embed_raw)
        shared_features = self.common_act(shared_features)
        image_embed_temporal = self.common_ln(shared_features) # [Total_Images, Seq, D]

        ind_cls = None
        valid_mask = None

        if batch_indications is not None and self.abl_chg_no_indication != 'yes':
            ind_inputs = self.tokenization(batch_indications, device=device)
            ind_outputs = self.text_encoder(**ind_inputs)

            hidden_states = ind_outputs.last_hidden_state
            if hidden_states.shape[0] == 1 and hidden_states.shape[1] == 1 and self.training:
                hidden_states_padded = hidden_states.repeat(1, 2, 1)
                ind_embed = self.ind_projection(hidden_states_padded)[:, :1, :]
            else:
                ind_embed = self.ind_projection(hidden_states)

            ind_cls = ind_embed[:, 0, :].unsqueeze(1) # [B, 1, D]

            valid_mask = torch.tensor([("[NHI]" not in ind) for ind in batch_indications], device=device).bool()
            ind_cls[~valid_mask] = 0.0

        ownership_maps = (
            batch_image_sample_indices,
            batch_image_history_indices,
            batch_image_valid_mask,
        )
        if any(value is None for value in ownership_maps):
            raise ValueError(
                "Stage 1 requires image sample/history ownership maps from "
                "MIMICCXRPretrainCollator."
            )

        image_sample_indices = torch.as_tensor(
            batch_image_sample_indices, dtype=torch.long, device=device
        )
        image_history_indices = torch.as_tensor(
            batch_image_history_indices, dtype=torch.long, device=device
        )
        image_valid_mask = torch.as_tensor(
            batch_image_valid_mask, dtype=torch.bool, device=device
        )
        if not (
            image_sample_indices.numel()
            == image_history_indices.numel()
            == image_valid_mask.numel()
            == image_embed_temporal.shape[0]
        ):
            raise ValueError("Stage 1 image ownership maps do not match the flattened image batch.")

        fused_cur_list = []
        fused_pri_lists = [[] for _ in range(max_history)]
        hist_padding_bool_list_for_batch = []

        L_patches = image_embed_temporal.shape[1]
        placeholder_embed = torch.zeros((L_patches, self.args['hidden_size']), device=device)
        null_history_feat_base = self.null_history_embed.expand(L_patches, -1)

        for s in range(batch_size):
            delta_t_list = batch_historical_delta_t[s] if (batch_historical_delta_t is not None and s < len(batch_historical_delta_t)) else []

            cur_mask = (
                (image_sample_indices == s)
                & (image_history_indices == 0)
                & image_valid_mask
            )

            if torch.any(cur_mask):
                cur_feat = image_embed_temporal[cur_mask][0]
                if self.args.get('use_temporal_embeddings', True):
                    cur_time_bucket = torch.tensor(0, device=device, dtype=torch.long)
                    cur_time_feat = self.time_bucket_embed(cur_time_bucket)
                    cur_feat = cur_feat + self.temp_pos_embed[0].squeeze(0) + cur_time_feat
                fused_cur_list.append(cur_feat)
            else:
                missing_current = placeholder_embed
                if self.args.get('use_temporal_embeddings', True):
                    missing_current = missing_current + self.temp_pos_embed[0].squeeze(0)
                fused_cur_list.append(missing_current)

            padding_mask_list_for_sample = []

            for h in range(max_history):
                hist_idx = min(h + 1, self.temp_pos_embed.shape[0] - 1)
                p_mask = (
                    (image_sample_indices == s)
                    & (image_history_indices == h + 1)
                    & image_valid_mask
                )

                if torch.any(p_mask):
                    hist_feat = image_embed_temporal[p_mask][0]
                    if self.args.get('use_temporal_embeddings', True):
                        days = delta_t_list[h] if h < len(delta_t_list) else -1
                        bucket_id = get_time_bucket_id(days)
                        time_feat = self.time_bucket_embed(torch.tensor(bucket_id, device=device, dtype=torch.long))
                        hist_feat = hist_feat + self.temp_pos_embed[hist_idx].squeeze(0) + time_feat

                    fused_pri_lists[h].append(hist_feat)
                    padding_mask_list_for_sample.append(False)
                else:
                    null_feat = null_history_feat_base
                    if self.args.get('use_temporal_embeddings', True):
                        null_feat = null_feat + self.temp_pos_embed[hist_idx].squeeze(0)
                    fused_pri_lists[h].append(null_feat)
                    padding_mask_list_for_sample.append(True)

            hist_padding_bool_list_for_batch.append(torch.tensor(padding_mask_list_for_sample, dtype=torch.bool, device=device))

        V_cur_raw = torch.stack(fused_cur_list) if fused_cur_list else torch.empty(0, L_patches, self.args['hidden_size'], device=device)

        fused_prior_tensors = []
        for h in range(max_history):
            if fused_pri_lists[h]:
                fused_prior_tensors.append(torch.stack(fused_pri_lists[h]))
            else:
                fused_prior_tensors.append(torch.zeros(batch_size, L_patches, self.args['hidden_size'], device=device))

        V_hist_raw = torch.stack(fused_prior_tensors, dim=1) # [B, N, L, D]

        V_curr_global = V_cur_raw[:, 0, :].unsqueeze(1)       # [B, 1, D]
        hist_padding_mask = torch.stack(hist_padding_bool_list_for_batch, dim=0) # [B, N]

        all_history_masked = hist_padding_mask.all(dim=1)
        selector_padding_mask = hist_padding_mask.clone()
        if all_history_masked.any():
            selector_padding_mask[all_history_masked] = False

        if self.args.get('use_history_alignment', True):
            aligned_hist_list = []
            for n in range(max_history):
                hist_n = V_hist_raw[:, n, :, :] # [B, L, D]
                with torch.backends.cuda.sdp_kernel(enable_flash=True, enable_math=True, enable_mem_efficient=True):
                    aligned_n, _ = self.align_attn(query=V_cur_raw, key=hist_n, value=hist_n)
                aligned_hist_list.append(aligned_n)
            aligned_hist_all = torch.stack(aligned_hist_list, dim=1) # [B, N, L, D]
        else:
            aligned_hist_all = V_hist_raw
        V_hist_global = aligned_hist_all[:, :, 0, :]          # [B, N, D]

        B_val, N_val, L_val, D_in = aligned_hist_all.shape

        history_fusion_mode = self.args.get('history_fusion_mode', 'dual')
        if history_fusion_mode == 'mean':
            alpha_final = (~selector_padding_mask).to(V_hist_global.dtype)
            alpha_final = alpha_final / alpha_final.sum(dim=1, keepdim=True).clamp(min=1)
            alpha_sim = alpha_chg = alpha_final
            gate_val = torch.zeros_like(alpha_final)
        elif history_fusion_mode == 'shared':
            alpha_final = self.shared_history_selector(
                V_curr_global, V_hist_global, selector_padding_mask
            )
            alpha_sim = alpha_chg = alpha_final
            gate_val = torch.zeros_like(alpha_final)
        else:
            _ind_cls = get_dctfm_indication_query(ind_cls, self.abl_chg_no_indication)
            alpha_final, gate_val, alpha_sim, alpha_chg = self.history_selector(
                current_feat=V_curr_global,
                history_feats=V_hist_global,
                history_mask=selector_padding_mask,
                indication_query=_ind_cls,
                valid_mask=valid_mask if _ind_cls is not None else None
            )

        alpha_final_2d = alpha_final.contiguous().view(-1)[:B_val * N_val].view(B_val, N_val)
        alpha_sim_2d = alpha_sim.contiguous().view(-1)[:B_val * N_val].view(B_val, N_val)
        alpha_chg_2d = alpha_chg.contiguous().view(-1)[:B_val * N_val].view(B_val, N_val)

        intervention_keys = batch_study_ids if batch_study_ids is not None else list(range(batch_size))
        alpha_final_2d, alpha_sim_2d, alpha_chg_2d = apply_alpha_intervention(
            alpha_final_2d,
            alpha_sim_2d,
            alpha_chg_2d,
            hist_padding_mask,
            mode=self.args.get('alpha_intervention', 'learned'),
            sample_keys=intervention_keys,
            seed=self.args.get('alpha_intervention_seed', 1219),
        )

        all_missing_mask_2d = all_history_masked.view(B_val, 1).expand(B_val, N_val)

        alpha_final_masked = torch.where(all_missing_mask_2d, torch.zeros_like(alpha_final_2d), alpha_final_2d)
        alpha_sim_masked = torch.where(all_missing_mask_2d, torch.zeros_like(alpha_sim_2d), alpha_sim_2d)
        alpha_chg_masked = torch.where(all_missing_mask_2d, torch.zeros_like(alpha_chg_2d), alpha_chg_2d)

        alpha_squeeze = alpha_final_masked

        if history_fusion_mode in ('mean', 'shared'):
            baseline_features, baseline_weights = aggregate_history_baseline(
                V_cur_raw,
                aligned_hist_all,
                hist_padding_mask,
                alpha_final_masked,
                history_fusion_mode,
                shared_gain=self.gamma_shared,
            )
            V_cur_enhanced = self.common_ln(baseline_features)
            alpha_squeeze = baseline_weights
        else:
            alpha_sim_exp = alpha_sim_masked.view(B_val, N_val, 1, 1)
            alpha_chg_exp = alpha_chg_masked.view(B_val, N_val, 1, 1)
            V_curr_expanded = V_cur_raw.unsqueeze(1).expand(-1, N_val, -1, -1)
            D_out = self.args.get('hidden_size', 768)
            g_exp = gate_val.view(B_val, N_val, 1, 1)
            chg_channel_weight, sim_channel_weight = get_channel_mixing_weights(
                g_exp, pure_chg=self.pure_chg, pure_sim=self.pure_sim
            )

            V_curr_flat = V_curr_expanded.reshape(B_val * N_val, L_val, D_out)
            V_hist_flat = aligned_hist_all.reshape(B_val * N_val, L_val, D_out)
            prior_explain_flat, _ = self.change_cross_attn(
                query=V_curr_flat,
                key=V_hist_flat,
                value=V_hist_flat,
                need_weights=False
            )
            prior_explain_flat = self.change_attn_ln(prior_explain_flat)
            prior_explain = prior_explain_flat.reshape(B_val, N_val, L_val, D_out)

            change_signal = V_curr_expanded - prior_explain
            concat_chg = torch.cat([V_curr_expanded, change_signal], dim=-1)
            V_delta_all = self.delta_proj(
                concat_chg.view(B_val * N_val * L_val, -1)
            ).view(B_val, N_val, L_val, D_out)
            V_delta_fused = torch.sum(
                V_delta_all * alpha_chg_exp * chg_channel_weight, dim=1
            )

            sim_feat = V_curr_expanded * aligned_hist_all
            concat_sim = torch.cat([V_curr_expanded, aligned_hist_all, sim_feat], dim=-1)
            V_stable_all = self.stable_proj(
                concat_sim.view(B_val * N_val * L_val, -1)
            ).view(B_val, N_val, L_val, D_out)
            V_stable_fused = torch.sum(
                V_stable_all * alpha_sim_exp * sim_channel_weight, dim=1
            )

            if self.pure_chg:
                g_chg = self.gamma_chg
                g_sim = 0.0
            elif self.pure_sim:
                g_chg = 0.0
                g_sim = self.gamma_sim
            else:
                g_chg = self.gamma_chg if self.abl_dual in ('both', 'chg') else 0.0
                g_sim = self.gamma_sim if self.abl_dual in ('both', 'sim') else 0.0
            V_cur_enhanced = self.common_ln(
                V_cur_raw + g_chg * V_delta_fused + g_sim * V_stable_fused
            )


        V_spatial_fused = V_cur_enhanced # [B, L, D]

        img_cls_st_all_tokens = self.img_proj_dynamic(V_spatial_fused)  # [B, L, text_dim]
        img_cls_st = img_cls_st_all_tokens[:, 0, :]                     # [B, text_dim]

        attached_trainer = getattr(self, '_trainer', None)
        is_sanity = attached_trainer is not None and attached_trainer.sanity_checking
        ddp_ready = dist.is_available() and dist.is_initialized() and not is_sanity

        local_ids_fused = torch.arange(batch_size, device=device, dtype=torch.long) + (global_rank * 100000 if ddp_ready else 0)

        if ddp_ready:
            img_cls_st_all = torch.cat(distNNF.all_gather(img_cls_st), dim=0)
            txt_cls_all    = torch.cat(distNNF.all_gather(txt_cls),    dim=0)
            id_list = [torch.empty_like(local_ids_fused) for _ in range(dist.get_world_size())]
            dist.all_gather(id_list, local_ids_fused)
            ids_fused_all = torch.cat(id_list, dim=0)
        else:
            img_cls_st_all, txt_cls_all, ids_fused_all = img_cls_st, txt_cls, local_ids_fused

        ids_fused_np = ids_fused_all.detach().cpu().numpy()

        instance_loss_st = self.global_alignment_loss(img_cls_st_all, txt_cls_all, ids_fused_np, ids_fused_np)

        total_loss = instance_loss_st

        if torch.isnan(total_loss) or torch.isinf(total_loss):
            raise FloatingPointError(
                "Stage 1 produced a non-finite loss. Check the input batch and model state."
            )

        loss_dict = {
            'loss': total_loss,
            'instance_loss': total_loss,
            'instance_loss_st': instance_loss_st,
            'instance_loss_cur': torch.tensor(0.0, device=device),
            'loss_ind_img': torch.tensor(0.0, device=device),
            'alpha': alpha_squeeze,
            'gate_val': gate_val.squeeze(-1)
        }

        if is_empty_batch:
            loss_dict = {k: v * 0.0 if isinstance(v, torch.Tensor) else 0.0 for k, v in loss_dict.items()}

        return loss_dict



    def training_step(self, batch, batch_idx):
        (
            study_ids_debug,
            images_tensor,
            reports_ffs,
            patient_ids_array,
            batch_view_positions,
            batch_indications,
            batch_sample_pids,
            study_ids_mpc,
            batch_historical_delta_t,
            batch_image_sample_indices,
            batch_image_history_indices,
            batch_image_valid_mask,
        ) = batch

        loss_dict = self(
            images_tensor,
            reports_ffs,
            patient_ids_array,
            batch_view_positions,
            study_ids_mpc,
            batch_indications,
            batch_sample_pids,
            batch_historical_delta_t,
            batch_study_ids=study_ids_debug,
            batch_image_sample_indices=batch_image_sample_indices,
            batch_image_history_indices=batch_image_history_indices,
            batch_image_valid_mask=batch_image_valid_mask,
        )

        alpha_weights = loss_dict.pop('alpha')
        gate_values = loss_dict.pop('gate_val')

        ent_per_sample = - torch.sum(alpha_weights * torch.log(alpha_weights + 1e-9), dim=-1)
        valid_batch_mask = alpha_weights.sum(dim=-1) > 0.5

        if valid_batch_mask.any():
            alpha_entropy = ent_per_sample[valid_batch_mask].mean()
        else:
            alpha_entropy = torch.tensor(0.0, device=self.device)

        base_entropy_weight = self.args.get('entropy_weight', 0.05)
        max_epochs = getattr(self.trainer, 'max_epochs', 50) or 50
        decay_ratio = max(0.0, 1.0 - (self.current_epoch / max_epochs))
        current_entropy_weight = base_entropy_weight * decay_ratio

        loss_dict['loss'] = loss_dict['loss'] - (current_entropy_weight * alpha_entropy)
        loss_dict['ent_weight'] = current_entropy_weight

        avg_alpha_recent = alpha_weights[:, 0].mean() if alpha_weights.shape[1] > 0 else torch.tensor(0.0, device=self.device)

        loss_dict['alpha_entropy'] = alpha_entropy
        loss_dict['avg_alpha_h1'] = avg_alpha_recent
        loss_dict['train_gate_mean'] = gate_values.mean()
        loss_dict['gamma_chg'] = self.gamma_chg.detach().mean()
        loss_dict['gamma_sim'] = self.gamma_sim.detach().mean()
        if hasattr(self, 'gamma_shared'):
            loss_dict['gamma_shared'] = self.gamma_shared.detach().mean()


        self.log_dict({f'train_step_{k}': v for k, v in loss_dict.items()},
                      on_step=True, on_epoch=False,
                      batch_size=len(reports_ffs),
                      prog_bar=False,
                      sync_dist=True)

        self.log('loss', loss_dict.get('loss', 0.0), prog_bar=True, on_step=True, on_epoch=False, sync_dist=True)

        if 'instance_loss_st' in loss_dict:
            self.log('L_G_st', loss_dict['instance_loss_st'], prog_bar=True, on_step=True, on_epoch=False, sync_dist=True)

        if 'instance_loss_cur' in loss_dict:
            self.log('L_G_cur', loss_dict['instance_loss_cur'], prog_bar=True, on_step=True, on_epoch=False, sync_dist=True)

        if 'loss_ind_img' in loss_dict:
            self.log('L_ind_img', loss_dict['loss_ind_img'], prog_bar=True, on_step=True, on_epoch=False, sync_dist=True)

        if 'ent_weight' in loss_dict:
            self.log('Ent_W', loss_dict['ent_weight'], prog_bar=True, on_step=True, on_epoch=False, sync_dist=False)

        # --- Print Log ---
        if batch_idx % self.args['print_step'] == 0 or batch_idx + 1 == self.trainer.num_training_batches:
            cur_loss_item = ', '.join([f"{k} = {round(v.detach().item() if isinstance(v, torch.Tensor) else v, 4)}" for k, v in loss_dict.items()])
            pgs = self.optimizers().param_groups
            lr_str = f"{pgs[0]['lr']}" if len(pgs) > 0 else "N/A"
            self.mylog.info(f"Epoch {self.current_epoch}, train step {batch_idx}/{self.trainer.num_training_batches}, {cur_loss_item}, lr: {lr_str}")

        # Update Metrics
        for key, loss in loss_dict.items():
            if f"{key}" in self.train_loss_metric:
                metric_val = loss.detach() if isinstance(loss, torch.Tensor) else loss
                self.train_loss_metric[f"{key}"].update(metric_val)

        return loss_dict['loss']


    def validation_step(self, batch, batch_idx):
        (
            study_ids_debug,
            images_tensor,
            reports_ffs,
            patient_ids_array,
            batch_view_positions,
            batch_indications,
            batch_sample_pids,
            study_ids_mpc,
            batch_historical_delta_t,
            batch_image_sample_indices,
            batch_image_history_indices,
            batch_image_valid_mask,
        ) = batch

        loss_dict = self(
            images_tensor,
            reports_ffs,
            patient_ids_array,
            batch_view_positions,
            study_ids_mpc,
            batch_indications,
            batch_sample_pids,
            batch_historical_delta_t,
            batch_study_ids=study_ids_debug,
            batch_image_sample_indices=batch_image_sample_indices,
            batch_image_history_indices=batch_image_history_indices,
            batch_image_valid_mask=batch_image_valid_mask,
        )

        alpha_weights = loss_dict.pop('alpha')
        gate_values = loss_dict.pop('gate_val')
        ent_per_sample = - torch.sum(alpha_weights * torch.log(alpha_weights + 1e-9), dim=-1)
        valid_batch_mask = alpha_weights.sum(dim=-1) > 0.5

        if valid_batch_mask.any():
            alpha_entropy = ent_per_sample[valid_batch_mask].mean()
        else:
            alpha_entropy = torch.tensor(0.0, device=self.device)
        avg_alpha_recent = alpha_weights[:, 0].mean() if alpha_weights.shape[1] > 0 else torch.tensor(0.0, device=self.device)

        loss_dict['alpha_entropy'] = alpha_entropy
        loss_dict['avg_alpha_h1'] = avg_alpha_recent
        loss_dict['val_gate_mean'] = gate_values.mean()

        self.log_dict({f'val_step_{k}': v for k, v in loss_dict.items()}, on_epoch=False, on_step=True,
                      batch_size=len(reports_ffs), prog_bar=True, sync_dist=True)

        if batch_idx % self.args['print_step'] == 0 or batch_idx + 1 == self.trainer.num_val_batches[0]:
             cur_loss_item = ', '.join([f"{k} = {round(v.detach().item(), 4)}" for k, v in loss_dict.items()])
             self.mylog.info(f"Epoch {self.current_epoch}, val step {batch_idx}/{self.trainer.num_val_batches[0]}, {cur_loss_item}, lr: {self.optimizers().param_groups[0]['lr']}")

        for key, loss in loss_dict.items():
            if f"{key}" in self.val_loss_metric:
                self.val_loss_metric[f"{key}"].update(loss)


    def test_step(self, batch, batch_idx):
        import time
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        start = time.time()

        (
            study_ids_debug,
            images_tensor,
            reports_ffs,
            patient_ids_array,
            batch_view_positions,
            batch_indications,
            batch_sample_pids,
            study_ids_mpc,
            batch_historical_delta_t,
            batch_image_sample_indices,
            batch_image_history_indices,
            batch_image_valid_mask,
        ) = batch

        loss_dict = self(
            images_tensor,
            reports_ffs,
            patient_ids_array,
            batch_view_positions,
            study_ids_mpc,
            batch_indications,
            batch_sample_pids,
            batch_historical_delta_t,
            batch_study_ids=study_ids_debug,
            batch_image_sample_indices=batch_image_sample_indices,
            batch_image_history_indices=batch_image_history_indices,
            batch_image_valid_mask=batch_image_valid_mask,
        )
        if torch.cuda.is_available():
                torch.cuda.synchronize()
        end = time.time()
        self.time_sum += end - start
        self.test_sample_count += len(reports_ffs)
        self.log_dict({f'test_step_{k}': v for k, v in loss_dict.items()}, on_epoch=False, on_step=True,
                      batch_size=len(reports_ffs), prog_bar=True, sync_dist=True)

        if batch_idx % self.args['print_step'] == 0 or batch_idx + 1 == self.trainer.num_test_batches[0]:
             cur_loss_item = ', '.join([f"{k} = {round(v.detach().item(), 4)}" for k, v in loss_dict.items()])
             self.mylog.info(f"Epoch {self.current_epoch}, test step {batch_idx}/{self.trainer.num_test_batches[0]}, {cur_loss_item}, lr: {self.optimizers().param_groups[0]['lr']}")

    def on_train_epoch_end(self):
        cur_all_loss = {}
        for key, metric in self.train_loss_metric.items():
            avg_metric = metric.compute()
            metric.reset()
            cur_all_loss[key] = avg_metric
        self.log_dict(
            {f'train_epoch_{k}': v for k, v in cur_all_loss.items()},
            on_epoch=True,
            on_step=False,
            prog_bar=True,
            sync_dist=True,
        )
        cur_loss_item = ', '.join([f"{k} = {round(v.item(), 4)}" for k, v in cur_all_loss.items()])
        self.mylog.info(f"Epoch {self.current_epoch}, Training End, {cur_loss_item}, lr: {self.optimizers().param_groups[0]['lr']}\n" + "#"*30)


    def on_fit_start(self):
        """Ensure all metrics are on the correct GPU device before training/validation."""
        device = self.device
        self.train_loss_metric = self.train_loss_metric.to(device)
        self.val_loss_metric = self.val_loss_metric.to(device)


    def on_validation_epoch_end(self):
        cur_all_loss = {}
        for key, metric in self.val_loss_metric.items():
            avg_metric = metric.compute()
            metric.reset()
            cur_all_loss[key] = avg_metric
        self.log_dict(
            {f'val_epoch_{k}': v for k, v in cur_all_loss.items()},
            on_epoch=True,
            on_step=False,
            prog_bar=True,
            sync_dist=True,
        )

        if cur_all_loss['loss'] < self.val_min_losses["loss"]:
            self.val_min_losses = {**cur_all_loss, "epoch": self.current_epoch}

        cur_loss_item = ', '.join([f"{k} = {round(v.item(), 4)}" for k, v in cur_all_loss.items()])
        best_loss_item = ', '.join([f"{k} = {v if isinstance(v, int) else round(v.item(), 4)}" for k, v in self.val_min_losses.items()])
        self.mylog.info("#"*30 + f"\nEpoch {self.current_epoch}, Validation End, Current: {cur_loss_item}\nBest: {best_loss_item}, lr: {self.optimizers().param_groups[0]['lr']}\n")


    def on_test_epoch_end(self):
        avg_time = self.time_sum / max(self.test_sample_count, 1)

        if self.trainer.is_global_zero:
            print(f"Total inference time: {self.time_sum:.2f}s, Average time per sample: {avg_time:.4f}s")
            self.mylog.info(f"Total inference time: {self.time_sum:.2f}s, Average time per sample: {avg_time:.4f}s")
            self.mylog.info("#"*30 + "\nPretrain Test End.\n")



class Finetune(pl.LightningModule):
    """Stage 2 longitudinal radiology report generation module."""

    def __init__(
            self,
            args: Dict,
            tokenizer: AutoTokenizer,
            cxr_tokenizer: AutoTokenizer,
            logger,
            **kwargs,
    ):
        super().__init__()
        self.save_hyperparameters(ignore=['tokenizer', 'cxr_tokenizer', 'logger'])
        self.args = args
        self.abl_anchor = args.get('abl_anchor', 'p0')
        self.abl_fusion = args.get('abl_fusion', 'attention')
        self.abl_dual = args.get('abl_dual', 'both')
        self.pure_chg = args.get('pure_chg', 'no') == 'yes'
        self.pure_sim = args.get('pure_sim', 'no') == 'yes'
        self.abl_chg_no_indication = args.get('abl_chg_no_indication', 'no')
        if int(os.environ.get('LOCAL_RANK', '0')) == 0:
            state = 'DISABLED' if self.abl_chg_no_indication == 'yes' else 'ENABLED'
            print(f"[Config] Stage 2 DCTFM indication query: {state}; CMCF indication remains available")
        self.tokenizer = tokenizer
        self.cxr_tokenizer = cxr_tokenizer

        self.bert_tokenizer = cxr_tokenizer

        self.mylog = logger
        hidden_size = args['hidden_size']
        num_heads = args.get('num_heads', 8)
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.max_history = args.get('max_history', 5)

        # 1. Visual Backbone (RadDINO + Adapter)
        print(f"[Init] Loading Visual Encoder from: {args['rad_dino_path']}")
        self.image_encoder = AutoModel.from_pretrained(args['rad_dino_path'])
        image_dim = self.image_encoder.config.hidden_size

        if hasattr(self.image_encoder, 'gradient_checkpointing_enable'):
            self.image_encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        self.image_encoder.config.use_cache = False

        self.common_adapter = nn.Linear(image_dim, args['hidden_size'])
        self.common_act = nn.GELU()
        self.common_ln = nn.LayerNorm(args['hidden_size'])

        bert_path = args['cxr_bert_path']
        print(f"[Init] Loading Text Encoder from: {bert_path}")

        self.text_encoder = self.build_text_encoder()

        self.ln_1 = nn.LayerNorm(image_dim)

        if len(self.cxr_tokenizer) > self.text_encoder.config.vocab_size:
            print(f"[Fix] Resizing Text Encoder Embeddings: {self.text_encoder.config.vocab_size} -> {len(self.cxr_tokenizer)}")
            self.text_encoder.resize_token_embeddings(len(self.cxr_tokenizer))

        text_dim = self.text_encoder.config.hidden_size

        # Positional Embeddings
        with open(args['view_position_embed'], encoding="utf-8") as view_file:
            self.vp2id = json.load(view_file)
        self.vp_pos_embed = nn.Parameter(torch.randn(len(self.vp2id), 1, image_dim), requires_grad=True)
        # Temp Pos: [Current + History]
        self.temp_pos_embed = nn.Parameter(torch.randn(self.args.get('max_history', 5) + 1, 1, args['hidden_size']) * 0.02, requires_grad=True)

        self.layer_fusion = LayerwiseFusion(num_layers=3)
        # Embeddings for Null & Time
        self.null_history_embed = nn.Parameter(torch.randn(1, args['hidden_size']) * 0.02)

        # Time Bucket Embedding
        self.num_time_buckets = 13
        self.time_bucket_embed = nn.Embedding(self.num_time_buckets, args['hidden_size'])
        nn.init.normal_(self.time_bucket_embed.weight, std=0.02)

        self.history_selector = DualChannelHistorySelector(
            hidden_size=args['hidden_size'],
            num_heads=args.get('num_heads', 8),
            pure_chg=self.pure_chg,
            pure_sim=self.pure_sim,
        )
        history_fusion_mode = args.get('history_fusion_mode', 'dual')
        if history_fusion_mode == 'shared':
            self.shared_history_selector = SharedHistorySelector(
                args['hidden_size'], num_heads=args.get('num_heads', 8)
            )
        if history_fusion_mode in ('mean', 'shared'):
            self.gamma_shared = nn.Parameter(torch.zeros(1))

        self.align_attn = nn.MultiheadAttention(
            embed_dim=args['hidden_size'],
            num_heads=num_heads,
            batch_first=True
        )


        self.delta_proj = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.GELU(),
            nn.Linear(hidden_size, hidden_size)
        )

        self.stable_proj = nn.Sequential(
            nn.Linear(hidden_size * 3, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.GELU(),
            nn.Linear(hidden_size, hidden_size)
        )

        self.change_cross_attn = nn.MultiheadAttention(
            embed_dim=hidden_size,
            num_heads=8,
            batch_first=True,
            dropout=0.1
        )
        self.change_attn_ln = nn.LayerNorm(hidden_size)

        self.gamma_chg = nn.Parameter(torch.zeros(1))
        self.gamma_sim = nn.Parameter(torch.zeros(1))

        self.decoder_type = args.get('decoder_type', 'gpt')
        print("[Init] Initializing DistilGPT2 with cross-attention.")
        self.text_decoder = self.build_text_decoder_cross_attn()
        self.text_decoder.decoder.resize_token_embeddings(len(self.tokenizer))
        self.decoder_dim = self.text_decoder.decoder.config.hidden_size
        self.text_decoder.train()

        print(f"[Init] Detected Decoder Hidden Size: {self.decoder_dim}")

        # Projection layers and cross-modal fusion


        self.ind_projection = ProjectionHead(text_dim, args['hidden_size'] * 2, args['hidden_size'])

        self.history_text_proj = nn.Linear(text_dim, args['hidden_size'])

        cross_config = AutoConfig.from_pretrained(args['cxr_bert_path'], trust_remote_code=True)
        cross_config.hidden_size = args['hidden_size']
        self.cross_modal_fusion = BertCrossLayer(cross_config)


        nn.init.normal_(self.history_text_proj.weight, std=0.02)


        self.image_encoder.eval()
        for param in self.image_encoder.parameters():
            param.requires_grad = False

        if args.get('freeze_finetune_text_encoder', True):
            print("[Config] Freezing CXR-BERT Text Encoder (Except Embeddings)")
            self.text_encoder.eval()
            for name, param in self.text_encoder.named_parameters():
                if "embeddings" in name:
                    param.requires_grad = True
                else:
                    param.requires_grad = False
        else:
            print("[Config] Unfreezing CXR-BERT Text Encoder (Fine-tuning)")
            self.text_encoder.train(True)
            for param in self.text_encoder.parameters(): param.requires_grad = True

        self.trainable_modules = [
            self.common_adapter, self.common_ln, self.common_act,
            self.ln_1,
            self.vp_pos_embed, self.temp_pos_embed,
            self.null_history_embed, self.time_bucket_embed,
            self.layer_fusion,
            self.align_attn,
            self.ind_projection,
            self.history_text_proj,
            self.cross_modal_fusion
        ]
        if history_fusion_mode == 'dual':
            self.trainable_modules.extend([
                self.history_selector,
                self.delta_proj,
                self.stable_proj,
                self.gamma_chg,
                self.gamma_sim,
                self.change_cross_attn,
                self.change_attn_ln,
            ])
        else:
            inactive_dual_modules = [
                self.history_selector,
                self.delta_proj,
                self.stable_proj,
                self.change_cross_attn,
                self.change_attn_ln,
            ]
            for module in inactive_dual_modules:
                for parameter in module.parameters():
                    parameter.requires_grad = False
            self.gamma_chg.requires_grad = False
            self.gamma_sim.requires_grad = False
            if hasattr(self, 'shared_history_selector'):
                self.trainable_modules.append(self.shared_history_selector)
            self.trainable_modules.append(self.gamma_shared)

        for module in self.trainable_modules:
            if isinstance(module, nn.Parameter):
                module.requires_grad = True
            elif module is not None:
                module.train(True)
                for param in module.parameters(): param.requires_grad = True


        # Metrics & Logging Init
        self.val_best_scores = {"best_epoch": -1, 'best_monitor_metric': -1}
        self.time_sum = 0
        self.test_sample_count = 0
        report_dir = os.path.join(args['checkpoint_dir'], 'reports')
        os.makedirs(report_dir, exist_ok=True)

        self.val_metrics = nn.ModuleDict({
            'train_loss': torchmetrics.MeanMetric(),
            'report_logger': ReportLogger(args['exp_dir_trial'], 'val'),
            'coco_metrics': COCOCaptionMetrics(metrics=["bleu", "cider", "rouge"]),
            'f1chexbert_metrics': F1CheXbertMetrics(chexbert_path=self.args['chexbert_path'], model_path=self.args['bert_path']),
            'radgraph_metrics': RadGraphMetrics(radgraph_path=self.args['radgraph_path'])
        })
        self.test_metrics = nn.ModuleDict({
            'report_logger': ReportLogger(args['exp_dir_trial'], 'test'),
            'coco_metrics': COCOCaptionMetrics(
                metrics=None if args.get('task') == 'test' else ["bleu", "cider", "rouge"]
            ),
            'f1chexbert_metrics': F1CheXbertMetrics(chexbert_path=self.args['chexbert_path'], model_path=self.args['bert_path']),
            'radgraph_metrics': RadGraphMetrics(radgraph_path=self.args['radgraph_path'])
        })

    def train(self, mode=True):
        """Keep frozen encoders in evaluation mode."""
        super().train(mode)
        if hasattr(self, 'image_encoder') and self.image_encoder is not None:
            self.image_encoder.eval()

        if hasattr(self, 'text_encoder') and self.text_encoder is not None:
            if self.args.get('freeze_finetune_text_encoder', True):
                self.text_encoder.eval()
        return self

    def build_text_encoder(self):
        enc_config = AutoConfig.from_pretrained(self.args['cxr_bert_path'], trust_remote_code=True)
        enc_config.vocab_size = len(self.cxr_tokenizer)
        enc_config.eos_token_id = self.cxr_tokenizer.eos_token_id
        enc_config.bos_token_id = self.cxr_tokenizer.bos_token_id
        enc_config.pad_token_id = self.cxr_tokenizer.pad_token_id
        enc_config.num_hidden_layers = self.args['text_encoder_num_layers']

        target_max_len = self.args.get('max_history_len', 512)
        enc_config.max_length = target_max_len

        if hasattr(enc_config, 'max_position_embeddings') and enc_config.max_position_embeddings < target_max_len:
            enc_config.max_position_embeddings = target_max_len

        return AutoModel.from_pretrained(
            self.args['cxr_bert_path'],
            config=enc_config,
            ignore_mismatched_sizes=True,
            trust_remote_code=True
        )


    def build_text_decoder_cross_attn(self):
        """Build DistilGPT2 with cross-attention through ``EncoderDecoderModel``."""
        import transformers
        from transformers import AutoConfig, AutoModelForCausalLM
        from transformers.configuration_utils import PretrainedConfig
        import torch.nn as nn

        class DummyEncoder(nn.Module):
            main_input_name = 'dummy'
            class DummyConfig(PretrainedConfig):
                model_type = 'bert'
            config = DummyConfig()

            def __init__(self, hidden_size):
                super().__init__()
                self.config.hidden_size = hidden_size

            def forward(self, *args, **kwargs): pass
            def get_output_embeddings(self): return None

            def tie_weights(self): pass
            def get_input_embeddings(self): return None

        decoder_path = self.args['decoder_path']
        config = AutoConfig.from_pretrained(decoder_path)
        config.add_cross_attention = True
        config.is_decoder = True

        decoder = AutoModelForCausalLM.from_pretrained(decoder_path, config=config)

        decoder.resize_token_embeddings(len(self.tokenizer))

        has_cross_attn = hasattr(decoder.transformer.h[0], 'crossattention')

        if has_cross_attn:
            self.mylog.info("DistilGPT2 cross-attention modules initialized successfully.")
            print("DistilGPT2 cross-attention modules initialized successfully.")
        else:
            raise ValueError("DistilGPT2 cross-attention modules were not initialized.")

        if not decoder.config.is_decoder:
            raise ValueError("DistilGPT2 is not configured as a decoder.")

        cgpt_path = self.args.get('cvt2distilgpt2_path', None)
        if cgpt_path and os.path.exists(cgpt_path):
            self.mylog.info(f"Loading Clinical-GPT2 initialization from {cgpt_path}")
            ckpt = torch.load(cgpt_path, map_location='cpu')
            state_dict = ckpt.get('state_dict', ckpt)

            curr_state_dict = decoder.state_dict()
            decoder_state_dict = {}

            for k, v in state_dict.items():
                if 'transformer' in k or 'lm_head' in k:
                    new_key = k[k.find('transformer'):] if 'transformer' in k else k[k.find('lm_head'):]

                    if new_key in curr_state_dict:
                        if v.shape == curr_state_dict[new_key].shape:
                            decoder_state_dict[new_key] = v
                        else:
                            self.mylog.info(
                                f"Adapting {new_key} from {v.shape} to {curr_state_dict[new_key].shape}."
                            )
                            if len(v.shape) == 2 and v.shape[1] == curr_state_dict[new_key].shape[1]:
                                min_vocab = min(v.shape[0], curr_state_dict[new_key].shape[0])
                                modified_v = curr_state_dict[new_key].clone()
                                modified_v[:min_vocab, :] = v[:min_vocab, :]
                                decoder_state_dict[new_key] = modified_v
                            else:
                                pass
                    else:
                        decoder_state_dict[new_key] = v

            if len(decoder_state_dict) > 0:
                missing, unexpected = decoder.load_state_dict(decoder_state_dict, strict=False)
                message = f"Loaded {len(decoder_state_dict)} Clinical-GPT2 tensors."
                self.mylog.info(message)
                print(message)
            else:
                self.mylog.info("No compatible GPT-2 tensors were found in the initialization checkpoint.")
                print("No compatible GPT-2 tensors were found in the initialization checkpoint.")
        else:
            self.mylog.info("Clinical-GPT2 initialization was not provided; using base DistilGPT2 weights.")

        dummy_encoder = DummyEncoder(hidden_size=decoder.config.hidden_size)

        encoder_decoder = transformers.EncoderDecoderModel(encoder=dummy_encoder, decoder=decoder)

        bos_token_id = self.tokenizer.bos_token_id if self.tokenizer.bos_token_id is not None else self.tokenizer.eos_token_id
        encoder_decoder.config.decoder_start_token_id = bos_token_id
        encoder_decoder.config.pad_token_id = self.tokenizer.pad_token_id

        self.mylog.info("Initialized the TALON DistilGPT2 encoder-decoder wrapper.")

        return encoder_decoder


    def tokenization_encoder(self, text, device=None, max_len=None):
        if max_len is None: max_len = 150
        inputs = self.cxr_tokenizer(text, padding=True, return_tensors='pt', max_length=max_len, truncation=True)
        inputs = {k: v.to(device) for k, v in inputs.items()}
        return inputs

    def tokenization_decoder(self, text, device=None, max_len=None):
        if max_len is None: max_len = self.args['max_length']
        inputs = self.tokenizer(text, padding=True, return_tensors='pt', max_length=max_len, truncation=True)
        inputs = {k: v.to(device) for k, v in inputs.items()}
        return inputs

    def image_encoder_forward(self, images, view_positions, device):
        with torch.no_grad():
            outputs = self.image_encoder(images, output_hidden_states=True)

        hidden_states = outputs.hidden_states
        layer_6 = hidden_states[6]
        layer_9 = hidden_states[9]
        layer_12 = outputs.last_hidden_state

        cls_token = layer_12[:, 0:1, :]
        patch_6 = layer_6[:, 1:, :]
        patch_9 = layer_9[:, 1:, :]
        patch_12 = layer_12[:, 1:, :]

        B_img, N_patch, D_emb = patch_6.shape
        H = W = int(math.sqrt(N_patch))

        patch_6_2d = patch_6.transpose(1, 2).reshape(B_img, D_emb, H, W)
        patch_9_2d = patch_9.transpose(1, 2).reshape(B_img, D_emb, H, W)
        patch_12_2d = patch_12.transpose(1, 2).reshape(B_img, D_emb, H, W)

        spatial_map_6 = patch_6_2d.mean(dim=1, keepdim=True)
        spatial_map_9 = patch_9_2d.mean(dim=1, keepdim=True)
        spatial_map_12 = patch_12_2d.mean(dim=1, keepdim=True)

        stacked_maps = torch.cat([spatial_map_6, spatial_map_9, spatial_map_12], dim=1)

        if getattr(self, '_collect_spatial', False):
            fusion_weights, sa_map = self.layer_fusion(stacked_maps, return_attn=True)
            self._last_sa_map = sa_map.detach().cpu()
        else:
            fusion_weights = self.layer_fusion(stacked_maps)
        fusion_weights = fusion_weights.view(B_img, 3, N_patch, 1)
        fusion_weights = torch.softmax(fusion_weights, dim=1)

        w_6, w_9, w_12 = fusion_weights.unbind(dim=1)
        fused_patches = patch_6 * w_6 + patch_9 * w_9 + patch_12 * w_12

        image_embed = torch.cat([cls_token, fused_patches], dim=1)

        valid_view_positions = [vp.split('_')[0] for vp in view_positions]
        image_pos_embed = []
        unknown_id = self.vp2id.get("UNKNOWN", 4)
        for vp in valid_view_positions:
            view_id = self.vp2id.get(vp, unknown_id)
            image_pos_embed.append(self.vp_pos_embed[view_id].to(device))

        image_pos_embed = torch.stack(image_pos_embed, dim=0) # [B, 1, D]
        image_embed = image_pos_embed + image_embed
        image_embed = self.ln_1(image_embed)

        return image_embed


    def obtain_decoder_input_ids(self, target_ids, target_mask):
        B = target_ids.shape[0]
        device = target_ids.device
        pad_id = self.tokenizer.pad_token_id
        bos_id = self.tokenizer.bos_token_id

        label_ids = target_ids.detach().clone()
        label_ids = label_ids.masked_fill(target_mask == 0, -100)
        if pad_id is not None:
            label_ids = label_ids.masked_fill(label_ids == pad_id, -100)

        bos = torch.full((B, 1), bos_id, dtype=target_ids.dtype, device=device)
        bos_mask = torch.ones((B, 1), dtype=target_mask.dtype, device=device)

        decoder_input_ids = torch.cat([bos, target_ids[:, :-1]], dim=1)
        decoder_attention_mask = torch.cat([bos_mask, target_mask[:, :-1]], dim=1)

        decoder_input_ids = decoder_input_ids.masked_fill(
            decoder_input_ids == -100, pad_id
        )

        return decoder_input_ids, decoder_attention_mask, label_ids

    def obtain_reference_reports(self, batch_target_reports):
        """Truncate references to the same token budget used for generation."""
        cleaned_reports = []
        for report in batch_target_reports:
            cleaned = report.replace("[BOS]", "").replace("[EOS]", "").strip()

            if self.tokenizer.bos_token:
                cleaned = cleaned.replace(self.tokenizer.bos_token, "")
            if self.tokenizer.eos_token:
                cleaned = cleaned.replace(self.tokenizer.eos_token, "")

            if not cleaned.strip():
                cleaned = "no finding"

            cleaned_reports.append(cleaned)

        max_len = self.args.get('max_length', 100)

        try:
            inputs = self.tokenizer(
                cleaned_reports,
                padding=True,
                max_length=max_len,
                truncation=True,
                return_tensors='pt'
            )
            reference_reports = self.tokenizer.batch_decode(
                inputs['input_ids'],
                skip_special_tokens=True
            )
            reference_reports = [r.strip() for r in reference_reports]
        except Exception as e:
            print(f"[Warning] Tokenizer truncation failed: {e}, using raw cleaned reports.")
            reference_reports = cleaned_reports

        return reference_reports


    def forward(self,
                batch_current_study_ids: List[int],
                all_images_tensor: torch.Tensor,
                sample_idx_map: torch.Tensor,
                history_idx_map: torch.Tensor,
                view_pos_list: List[str],
                is_valid_image_mask: torch.Tensor,

                # BERT IDs
                indication_ids: Optional[torch.Tensor] = None,
                indication_mask: Optional[torch.Tensor] = None,

                combined_history_ids: Optional[torch.Tensor] = None,
                combined_history_mask: Optional[torch.Tensor] = None,
                combined_history_token_type_ids: Optional[torch.Tensor] = None,

                batch_historical_delta_t: Optional[List[List[int]]] = None,
                batch_indications: Optional[List[str]] = None,
                batch_target_reports: Optional[List[str]] = None,
                target_ids: Optional[torch.Tensor] = None,
                target_mask: Optional[torch.Tensor] = None,
                mode='train',
                **kwargs):

        device = self.device
        batch_size = len(batch_current_study_ids)
        hidden_size = self.args['hidden_size']

        all_img_embeds_raw = self.image_encoder_forward(all_images_tensor, view_pos_list, device)
        shared_features = self.common_adapter(all_img_embeds_raw)
        shared_features = self.common_act(shared_features)
        all_img_embeds = self.common_ln(shared_features)

        ind_cls = None
        valid_mask = None
        if batch_indications is not None and self.abl_chg_no_indication != 'yes':
            ind_outputs = self.text_encoder(input_ids=indication_ids.to(device), attention_mask=indication_mask.to(device))
            ind_feat = ind_outputs.last_hidden_state

            if hasattr(self, 'ind_projection'):
                if ind_feat.shape[0] == 1 and ind_feat.shape[1] == 1 and self.training:
                    ind_feat_padded = ind_feat.repeat(1, 2, 1)
                    ind_embed_align = self.ind_projection(ind_feat_padded)[:, :1, :]
                else:
                    ind_embed_align = self.ind_projection(ind_feat)

                ind_cls = ind_embed_align[:, 0, :].unsqueeze(1) # [B, 1, hidden_size]

            valid_mask = torch.tensor([("[NHI]" not in ind) for ind in batch_indications], device=device).bool()
            ind_cls[~valid_mask] = 0.0


        current_feats_list = []
        history_feats_stack_list = []
        hist_padding_bool_list_for_batch = []

        L_patches = all_img_embeds.shape[1]
        placeholder_embed = torch.zeros((L_patches, hidden_size), device=device)
        null_history_feat_base = self.null_history_embed.expand(L_patches, -1)

        for batch_idx_loop in range(batch_size):
            sample_mask = (sample_idx_map == batch_idx_loop)
            delta_t_list = batch_historical_delta_t[batch_idx_loop] if batch_historical_delta_t is not None else []

            if not torch.any(sample_mask):
                null_curr = placeholder_embed
                if self.args.get('use_temporal_embeddings', True):
                    null_curr = null_curr + self.temp_pos_embed[0]
                current_feats_list.append(null_curr)

                hist_list = []
                for i in range(self.max_history):
                    null_history = null_history_feat_base
                    if self.args.get('use_temporal_embeddings', True):
                        null_history = null_history + self.temp_pos_embed[i+1]
                    hist_list.append(null_history)

                history_feats_stack_list.append(torch.stack(hist_list, dim=0))
                hist_padding_bool_list_for_batch.append(torch.tensor([True]*self.max_history, dtype=torch.bool, device=device))
                continue

            sample_embeds = all_img_embeds[sample_mask]
            sample_valid_mask = is_valid_image_mask[sample_mask]
            sample_hist_idxs = history_idx_map[sample_mask]

            # --- Current Fusion ---
            cur_mask = (sample_hist_idxs == 0) & sample_valid_mask
            if torch.any(cur_mask):
                cur_feat = sample_embeds[cur_mask][0]
                if self.args.get('use_temporal_embeddings', True):
                    cur_time_feat = self.time_bucket_embed(torch.tensor(0, device=device, dtype=torch.long))
                    cur_feat = cur_feat + self.temp_pos_embed[0] + cur_time_feat
            else:
                cur_feat = placeholder_embed
                if self.args.get('use_temporal_embeddings', True):
                    cur_feat = cur_feat + self.temp_pos_embed[0]

            current_feats_list.append(cur_feat)

            # --- History Fusion ---
            hist_list_for_sample = []
            padding_mask_list_for_sample = []

            for i in range(self.max_history):
                hist_idx = i + 1
                h_mask = (sample_hist_idxs == hist_idx) & sample_valid_mask

                if torch.any(h_mask):
                    hist_feat = sample_embeds[h_mask][0]
                    if self.args.get('use_temporal_embeddings', True):
                        days = delta_t_list[i] if i < len(delta_t_list) else -1
                        time_feat = self.time_bucket_embed(torch.tensor(get_time_bucket_id(days), device=device, dtype=torch.long))
                        hist_feat = hist_feat + self.temp_pos_embed[hist_idx] + time_feat

                    hist_list_for_sample.append(hist_feat)
                    padding_mask_list_for_sample.append(False)
                else:
                    null_feat = null_history_feat_base
                    if self.args.get('use_temporal_embeddings', True):
                        null_feat = null_feat + self.temp_pos_embed[hist_idx]
                    hist_list_for_sample.append(null_feat)
                    padding_mask_list_for_sample.append(True)

            history_feats_stack_list.append(torch.stack(hist_list_for_sample, dim=0))
            hist_padding_bool_list_for_batch.append(torch.tensor(padding_mask_list_for_sample, dtype=torch.bool, device=device))

        V_curr = torch.stack(current_feats_list)       # [B, L, D]
        V_hist = torch.stack(history_feats_stack_list) # [B, N, L, D]

        hist_padding_mask = torch.stack(hist_padding_bool_list_for_batch, dim=0) # [B, N]

        all_history_masked = hist_padding_mask.all(dim=1)
        selector_padding_mask = hist_padding_mask.clone()
        if all_history_masked.any():
            selector_padding_mask[all_history_masked] = False

        N = self.max_history

        if self.args.get('use_history_alignment', True):
            aligned_hist_list = []
            for n in range(N):
                hist_n = V_hist[:, n, :, :]
                with torch.backends.cuda.sdp_kernel(enable_flash=True, enable_math=True, enable_mem_efficient=True):
                    aligned_n, _ = self.align_attn(query=V_curr, key=hist_n, value=hist_n)
                aligned_hist_list.append(aligned_n)
            aligned_hist_all = torch.stack(aligned_hist_list, dim=1)
        else:
            aligned_hist_all = V_hist
        B_val, N_val, L_val, D_in = aligned_hist_all.shape

        V_curr_global = V_curr[:, 0, :].unsqueeze(1)        # [B, 1, D]
        V_hist_global = aligned_hist_all[:, :, 0, :]        # [B, N, D]

        history_fusion_mode = self.args.get('history_fusion_mode', 'dual')
        if history_fusion_mode == 'mean':
            alpha_final = (~selector_padding_mask).to(V_hist_global.dtype)
            alpha_final = alpha_final / alpha_final.sum(dim=1, keepdim=True).clamp(min=1)
            alpha_sim = alpha_chg = alpha_final
            gate_val = torch.zeros_like(alpha_final)
        elif history_fusion_mode == 'shared':
            alpha_final = self.shared_history_selector(
                V_curr_global, V_hist_global, selector_padding_mask
            )
            alpha_sim = alpha_chg = alpha_final
            gate_val = torch.zeros_like(alpha_final)
        else:
            _ind_cls = get_dctfm_indication_query(ind_cls, self.abl_chg_no_indication)
            alpha_final, gate_val, alpha_sim, alpha_chg = self.history_selector(
                current_feat=V_curr_global,
                history_feats=V_hist_global,
                history_mask=selector_padding_mask,
                indication_query=_ind_cls,
                valid_mask=valid_mask if _ind_cls is not None else None
            )

        alpha_final_2d = alpha_final.contiguous().view(-1)[:B_val * N_val].view(B_val, N_val)
        alpha_sim_2d = alpha_sim.contiguous().view(-1)[:B_val * N_val].view(B_val, N_val)
        alpha_chg_2d = alpha_chg.contiguous().view(-1)[:B_val * N_val].view(B_val, N_val)

        alpha_final_2d, alpha_sim_2d, alpha_chg_2d = apply_alpha_intervention(
            alpha_final_2d,
            alpha_sim_2d,
            alpha_chg_2d,
            hist_padding_mask,
            mode=self.args.get('alpha_intervention', 'learned'),
            sample_keys=batch_current_study_ids,
            seed=self.args.get('alpha_intervention_seed', 1219),
        )

        all_missing_mask_2d = all_history_masked.view(B_val, 1).expand(B_val, N_val)

        alpha_final_masked = torch.where(all_missing_mask_2d, torch.zeros_like(alpha_final_2d), alpha_final_2d)
        alpha_sim_masked = torch.where(all_missing_mask_2d, torch.zeros_like(alpha_sim_2d), alpha_sim_2d)
        alpha_chg_masked = torch.where(all_missing_mask_2d, torch.zeros_like(alpha_chg_2d), alpha_chg_2d)

        alpha_squeeze = alpha_final_masked # [B, N]

        if history_fusion_mode in ('mean', 'shared'):
            baseline_features, baseline_weights = aggregate_history_baseline(
                V_curr,
                aligned_hist_all,
                hist_padding_mask,
                alpha_final_masked,
                history_fusion_mode,
                shared_gain=self.gamma_shared,
            )
            V_cur_enhanced = self.common_ln(baseline_features)
            alpha_squeeze = baseline_weights
            spatial_heatmap_weight = (
                V_cur_enhanced - self.common_ln(V_curr)
            ).mean(dim=-1).detach()
        else:
            alpha_sim_exp = alpha_sim_masked.view(B_val, N_val, 1, 1)
            alpha_chg_exp = alpha_chg_masked.view(B_val, N_val, 1, 1)
            V_curr_expanded = V_curr.unsqueeze(1).expand(-1, N_val, -1, -1)
            D_out = self.args.get('hidden_size', 768)
            g_exp = gate_val.view(B_val, N_val, 1, 1)
            chg_channel_weight, sim_channel_weight = get_channel_mixing_weights(
                g_exp, pure_chg=self.pure_chg, pure_sim=self.pure_sim
            )

            V_curr_flat = V_curr_expanded.reshape(B_val * N_val, L_val, D_out)
            V_hist_flat = aligned_hist_all.reshape(B_val * N_val, L_val, D_out)
            prior_explain_flat, _ = self.change_cross_attn(
                query=V_curr_flat,
                key=V_hist_flat,
                value=V_hist_flat,
                need_weights=False
            )
            prior_explain_flat = self.change_attn_ln(prior_explain_flat)
            prior_explain = prior_explain_flat.reshape(B_val, N_val, L_val, D_out)

            change_signal = V_curr_expanded - prior_explain
            concat_chg = torch.cat([V_curr_expanded, change_signal], dim=-1)
            V_delta_all = self.delta_proj(
                concat_chg.view(B_val * N_val * L_val, -1)
            ).view(B_val, N_val, L_val, D_out)
            V_delta_fused = torch.sum(
                V_delta_all * alpha_chg_exp * chg_channel_weight, dim=1
            )

            sim_feat = V_curr_expanded * aligned_hist_all
            concat_sim = torch.cat([V_curr_expanded, aligned_hist_all, sim_feat], dim=-1)
            V_stable_all = self.stable_proj(
                concat_sim.view(B_val * N_val * L_val, -1)
            ).view(B_val, N_val, L_val, D_out)
            V_stable_fused = torch.sum(
                V_stable_all * alpha_sim_exp * sim_channel_weight, dim=1
            )

            if self.pure_chg:
                g_chg = self.gamma_chg
                g_sim = 0.0
            elif self.pure_sim:
                g_chg = 0.0
                g_sim = self.gamma_sim
            else:
                g_chg = self.gamma_chg if self.abl_dual in ('both', 'chg') else 0.0
                g_sim = self.gamma_sim if self.abl_dual in ('both', 'sim') else 0.0
            V_cur_enhanced = self.common_ln(
                V_curr + g_chg * V_delta_fused + g_sim * V_stable_fused
            )
            spatial_heatmap_weight = V_delta_fused.mean(dim=-1).detach()

        V_spatial_fused = V_cur_enhanced

        global_token = V_spatial_fused[:, 0:1, :] # [B, 1, D]
        patch_tokens = V_spatial_fused[:, 1:, :]

        B_p, L_patch, D_p = patch_tokens.shape
        if L_patch > 256:
            import math
            import torch.nn.functional as F
            H_p = int(math.sqrt(L_patch))
            W_p = H_p
            p_reshaped = patch_tokens.transpose(1, 2).reshape(B_p, D_p, H_p, W_p)
            p_pooled = F.adaptive_avg_pool2d(p_reshaped, (16, 16))
            V_final_seq = p_pooled.flatten(2).transpose(1, 2)
        else:
            V_final_seq = patch_tokens

        V_final_seq = torch.cat([global_token, V_final_seq], dim=1) # [B, 257, 768]

        # Fuse prior-report features with the visual prompt.
        if combined_history_ids is not None:
            text_encoder_kwargs = {
                'input_ids': combined_history_ids.to(device),
                'attention_mask': combined_history_mask.to(device),
            }
            if combined_history_token_type_ids is not None:
                text_encoder_kwargs['token_type_ids'] = combined_history_token_type_ids.to(device)

            hist_outputs = self.text_encoder(**text_encoder_kwargs)
            hist_text_feats_raw = hist_outputs.last_hidden_state
            hist_text_feats = self.history_text_proj(hist_text_feats_raw)

            extended_hist_mask = get_extended_attention_mask(
                combined_history_mask.to(device),
                combined_history_mask.shape,
                V_final_seq.device
            )

            if self.abl_fusion == 'attention':
                fusion_outputs = self.cross_modal_fusion(
                    hidden_states=V_final_seq,
                    encoder_hidden_states=hist_text_feats,
                    encoder_attention_mask=extended_hist_mask
                )
                V_fused_768 = fusion_outputs[0]
            else:
                V_fused_768 = V_final_seq

            if self.abl_anchor == 'none':
                fused_for_decoder = V_fused_768
                enc_attn_mask = torch.ones(V_fused_768.shape[0], V_fused_768.shape[1],
                                           device=device, dtype=torch.long)
            else:
                context_tokens = hist_text_feats
                ctx_mask = combined_history_mask.to(device)
                if combined_history_token_type_ids is not None:
                    ctx_mask = ctx_mask * (combined_history_token_type_ids.to(device) == 1).long()
                fused_for_decoder = torch.cat([context_tokens, V_fused_768], dim=1)
                vis_mask = torch.ones(V_fused_768.shape[0], V_fused_768.shape[1],
                                      device=device, dtype=ctx_mask.dtype)
                enc_attn_mask = torch.cat([ctx_mask, vis_mask], dim=1)

        else:
            V_fused_768 = V_final_seq
            fused_for_decoder = V_fused_768
            enc_attn_mask = None


        import transformers

        encoder_outputs = transformers.modeling_outputs.BaseModelOutput(
            last_hidden_state=fused_for_decoder
        )

        if mode == 'train':
            if target_ids is None:
                report_inputs = self.tokenization_decoder(batch_target_reports, device=device)
                target_ids = report_inputs['input_ids']
                target_mask = report_inputs['attention_mask'].long()
            else:
                target_ids = target_ids.to(device)
                if target_mask is None:
                    target_mask = (target_ids != -100).long()
                else:
                    target_mask = target_mask.to(device).long()

            decoder_input_ids, decoder_attention_mask, label_ids = \
                self.obtain_decoder_input_ids(target_ids, target_mask)

            outputs = self.text_decoder(
                decoder_input_ids=decoder_input_ids,
                decoder_attention_mask=decoder_attention_mask,
                encoder_outputs=encoder_outputs,
                attention_mask=enc_attn_mask,
                labels=label_ids,
                return_dict=True
            )

            return {
                'loss': outputs.loss,
                'alpha': alpha_squeeze,
                'gate_val': gate_val.squeeze(-1)
            }

        else:  # inference or test

            outputs = self.text_decoder.generate(
                encoder_outputs=encoder_outputs,
                attention_mask=enc_attn_mask,
                max_new_tokens=self.args.get('max_length', 100),
                min_new_tokens=self.args.get('min_length', None),
                num_beams=self.args.get('num_beams', 3),
                length_penalty=self.args.get('length_penalty', 1.0),
                no_repeat_ngram_size=self.args.get('no_repeat_ngram_size', 3),
                repetition_penalty=self.args.get('repetition_penalty', 1.0),
                early_stopping=True,
                eos_token_id=self.tokenizer.eos_token_id,
                pad_token_id=self.tokenizer.pad_token_id,
                return_dict_in_generate=True,
                use_cache=True,
                **kwargs
            )

            return outputs.sequences, {
                'alpha_trend': alpha_squeeze.tolist(),
                'spatial_heatmap': spatial_heatmap_weight.float().cpu().numpy(),
                'gate_value': gate_val.squeeze(-1).tolist(),
                'alpha_sim': alpha_sim_masked.tolist(),
                'alpha_chg': alpha_chg_masked.tolist()
            }


    def _postprocess_report(self, report: str) -> str:
         report = report.replace(self.tokenizer.bos_token, "").replace(self.tokenizer.eos_token, "").strip()
         report = re.sub(r'\s+', ' ', report).strip()
         return report


    def configure_optimizers(self):
        pt_lr = self.args.get('pt_lr', 1e-6)
        ft_lr = self.args['ft_lr']
        decoder_lr = self.args.get('decoder_lr', 5e-6)

        gate_lr = ft_lr * 10.0

        self.mylog.info(f"[Optimizer] Pretrained BERT LR (pt_lr): {pt_lr}")
        self.mylog.info(f"[Optimizer] TALON adapter LR: {ft_lr}")
        self.mylog.info(f"[Optimizer] Text Decoder LR: {decoder_lr}")
        self.mylog.info(f"[Optimizer] Temporal gain LR: {gate_lr}")

        no_decay_keywords = [
            "bias", "LayerNorm.weight", "layer_norm.weight",
            "ln_1.weight", "common_ln.weight"
        ]

        turbo_gate_keywords = ["gamma_chg", "gamma_sim", "gamma_shared"]

        pt_params_decay, pt_params_no_decay = [], []
        decoder_params_decay, decoder_params_no_decay = [], []
        talon_params_decay, talon_params_no_decay = [], []
        turbo_gate_params = []

        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue

            name_clean = name.replace("model.", "") if name.startswith("model.") else name
            is_no_decay = any(nd in name_clean for nd in no_decay_keywords)
            is_turbo_gate = any(tg in name_clean for tg in turbo_gate_keywords)

            if is_turbo_gate:
                turbo_gate_params.append(param)
                continue

            if 'text_decoder' in name_clean:
                if is_no_decay: decoder_params_no_decay.append(param)
                else: decoder_params_decay.append(param)
            elif 'text_encoder' in name_clean:
                if is_no_decay: pt_params_no_decay.append(param)
                else: pt_params_decay.append(param)
            else:
                if is_no_decay: talon_params_no_decay.append(param)
                else: talon_params_decay.append(param)

        wd_val = self.args.get('weight_decay', 0.1)
        optimizer_groups = [
            {'params': decoder_params_decay,    'lr': decoder_lr, 'weight_decay': wd_val},
            {'params': decoder_params_no_decay, 'lr': decoder_lr, 'weight_decay': 0.0},
            {'params': talon_params_decay,      'lr': ft_lr,      'weight_decay': wd_val},
            {'params': talon_params_no_decay,   'lr': ft_lr,      'weight_decay': 0.0},
            {'params': pt_params_decay,         'lr': pt_lr,      'weight_decay': wd_val},
            {'params': pt_params_no_decay,      'lr': pt_lr,      'weight_decay': 0.0},
            {'params': turbo_gate_params,       'lr': gate_lr,    'weight_decay': 0.0}
        ]

        optimizer = torch.optim.AdamW(optimizer_groups)

        if self.trainer.max_epochs is None: max_epochs = 50
        else: max_epochs = self.trainer.max_epochs

        num_training_steps = self.trainer.estimated_stepping_batches
        num_warmup_steps = int(num_training_steps * 0.05)

        self.mylog.info(f"Using Warmup Scheduler: {num_warmup_steps} warmup steps.")

        scheduler = get_linear_schedule_with_warmup(
            optimizer, num_warmup_steps=num_warmup_steps, num_training_steps=num_training_steps
        )

        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "step", "frequency": 1}
        }


    def training_step(self, batch, batch_idx):
        batch_size = len(batch['batch_current_study_ids'])
        device = self.device

        raw_indications = batch.get('raw_indication_list', [""] * batch_size)
        indication_enc = self.cxr_tokenizer(
            raw_indications,
            padding=True, truncation=True, max_length=64, return_tensors="pt"
        ).to(device)

        clean_indications = batch.get('clean_indication_list', ['[NHI]'] * batch_size)
        last_prior_ffs = batch.get('last_prior_ffs_list', ['[NHPR]'] * batch_size)

        history_enc = self.cxr_tokenizer(
            clean_indications,           # sentence A (indication)
            last_prior_ffs,
            padding=True,
            truncation=True,
            max_length=200,
            return_token_type_ids=True,
            return_tensors='pt'
        ).to(device)

        forward_output = self(
            batch_current_study_ids=batch['batch_current_study_ids'],
            all_images_tensor=batch['all_images_tensor'],
            sample_idx_map=batch['sample_idx_map'],
            history_idx_map=batch['history_idx_map'],
            view_pos_list=batch['view_pos_list'],
            is_valid_image_mask=batch['is_valid_image_mask'],

            indication_ids=indication_enc.input_ids,
            indication_mask=indication_enc.attention_mask,

            combined_history_ids=history_enc.input_ids,
            combined_history_mask=history_enc.attention_mask,
            combined_history_token_type_ids=history_enc.token_type_ids,

            target_ids=batch['target_ids'],
            batch_indications=raw_indications,
            batch_historical_delta_t=batch.get('batch_historical_delta_t', None),
            batch_target_reports=batch.get('batch_target_reports', None),
            mode='train'
        )

        lm_loss = forward_output['loss']
        alpha_weights = forward_output['alpha']
        gate_values = forward_output['gate_val']

        total_loss = lm_loss

        with torch.no_grad():
            ent_per_sample = -torch.sum(
                alpha_weights * torch.log(alpha_weights + 1e-9), dim=-1
            )
            valid_batch_mask = alpha_weights.sum(dim=-1) > 0.5

            if valid_batch_mask.any():
                alpha_entropy = ent_per_sample[valid_batch_mask].mean()
                alpha_max_per_sample = alpha_weights[valid_batch_mask].max(dim=-1).values
                alpha_max_mean = alpha_max_per_sample.mean()
                collapse_ratio = (alpha_max_per_sample > 0.85).float().mean()
            else:
                alpha_entropy = torch.tensor(0.0, device=device)
                alpha_max_mean = torch.tensor(0.0, device=device)
                collapse_ratio = torch.tensor(0.0, device=device)

            avg_alpha_recent = (
                alpha_weights[:, 0].mean()
                if alpha_weights.shape[1] > 0
                else torch.tensor(0.0, device=device)
            )

        log_dict = {
            'train_loss': total_loss.detach(),
            'lm_loss': lm_loss.detach(),
            'alpha_entropy': alpha_entropy,
            'alpha_max_mean': alpha_max_mean,
            'collapse_ratio': collapse_ratio,
            'avg_alpha_h1': avg_alpha_recent,
            'train_gate_mean': gate_values.mean().detach(),
            'gamma_chg': self.gamma_chg.detach().mean(),
            'gamma_sim': self.gamma_sim.detach().mean()
        }
        if hasattr(self, 'gamma_shared'):
            log_dict['gamma_shared'] = self.gamma_shared.detach().mean()

        self.log_dict(log_dict, on_step=True, on_epoch=True,
                    batch_size=batch_size, prog_bar=True, sync_dist=False)
        self.val_metrics.train_loss.update(total_loss.detach())

        if batch_idx % self.args['print_step'] == 0:
            opts = self.optimizers()
            if isinstance(opts, list):
                opts = opts[0]
            param_groups = opts.param_groups
            decoder_lr = param_groups[0]['lr'] if len(param_groups) > 0 else 'N/A'

            self.mylog.info(
                f"Epoch {self.current_epoch}, step {batch_idx}, "
                f"LM_Loss={lm_loss.item():.4f}, "
                f"Entropy={alpha_entropy.item():.3f}, "
                f"alpha_max={alpha_max_mean.item():.3f}, "
                f"Collapse={collapse_ratio.item():.2%}, "
                f"gamma_chg={self.gamma_chg.item():.4f}, "
                f"gamma_sim={self.gamma_sim.item():.4f}, "
                f"lr={decoder_lr}"
            )

        return total_loss


    def validation_step(self, batch, batch_idx):
        device = self.device
        batch_size = len(batch['batch_current_study_ids'])

        raw_indications = batch.get('raw_indication_list', [""] * batch_size)
        indication_enc = self.cxr_tokenizer(
            raw_indications,
            padding=True, truncation=True, max_length=64, return_tensors="pt"
        ).to(device)

        clean_indications = batch.get('clean_indication_list', ['[NHI]'] * batch_size)
        last_prior_ffs = batch.get('last_prior_ffs_list', ['[NHPR]'] * batch_size)

        history_enc = self.cxr_tokenizer(
            clean_indications,           # sentence A (indication)
            last_prior_ffs,
            padding=True,
            truncation=True,
            max_length=200,
            return_token_type_ids=True,
            return_tensors='pt'
        ).to(device)

        generated_ids, info_dict = self(
            batch_current_study_ids=batch['batch_current_study_ids'],
            all_images_tensor=batch['all_images_tensor'],
            sample_idx_map=batch['sample_idx_map'],
            history_idx_map=batch['history_idx_map'],
            view_pos_list=batch['view_pos_list'],
            is_valid_image_mask=batch['is_valid_image_mask'],

            indication_ids=indication_enc.input_ids,
            indication_mask=indication_enc.attention_mask,

            combined_history_ids=history_enc.input_ids,
            combined_history_mask=history_enc.attention_mask,
            combined_history_token_type_ids=history_enc.token_type_ids,

            target_ids=batch.get('target_ids'),
            batch_indications=raw_indications,
            batch_historical_delta_t=batch.get('batch_historical_delta_t'),
            batch_target_reports=None,

            mode='sample',
            do_sample=False
        )

        gate_values_list = info_dict.get('gate_value', [])
        if gate_values_list is not None:
            import numpy as np
            gate_arr = np.array(gate_values_list)
            if gate_arr.size > 0:
                val_gate_mean = gate_arr.mean().item()
                self.log('val_gate_mean', val_gate_mean, on_step=False, on_epoch=True, sync_dist=True, batch_size=batch_size)

        generated_reports = self.tokenizer.batch_decode(generated_ids, skip_special_tokens=True)
        generated_reports = [text.replace("[BOS]", "").replace("[EOS]", "").strip() for text in generated_reports]
        generated_reports = [text if len(text) > 0 else "..." for text in generated_reports]

        reference_reports = self.obtain_reference_reports(batch['batch_target_reports'])
        image_ids_for_metrics = [str(did) for did in batch['batch_current_dicom_ids']]

        if hasattr(self.val_metrics, 'report_logger'):
            self.val_metrics.report_logger.update(
                generated_reports,
                dicom_ids=image_ids_for_metrics,
                labels=reference_reports,
                alpha_trend=info_dict.get('alpha_trend'),
                gate_value=info_dict.get('gate_value'),
                alpha_sim=info_dict.get('alpha_sim'),
                alpha_chg=info_dict.get('alpha_chg')
            )

        self.val_metrics.f1chexbert_metrics.update(generated_reports, reference_reports, ids=image_ids_for_metrics)
        self.val_metrics.coco_metrics.update(generated_reports, reference_reports, ids=image_ids_for_metrics)
        self.val_metrics.radgraph_metrics.update(generated_reports, reference_reports, ids=image_ids_for_metrics)


    def test_step(self, batch, batch_idx):
        device = self.device
        batch_size = len(batch['batch_current_study_ids'])

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        start = time.time()

        self._collect_spatial = self.args.get('save_visualizations', False)

        raw_indications = batch.get('raw_indication_list', [""] * batch_size)
        indication_enc = self.cxr_tokenizer(
            raw_indications,
            padding=True, truncation=True, max_length=64, return_tensors="pt"
        ).to(device)

        clean_indications = batch.get('clean_indication_list', ['[NHI]'] * batch_size)
        last_prior_ffs = batch.get('last_prior_ffs_list', ['[NHPR]'] * batch_size)

        history_enc = self.cxr_tokenizer(
            clean_indications, last_prior_ffs,
            padding=True, truncation=True, max_length=200,
            return_token_type_ids=True, return_tensors='pt'
        ).to(device)

        # 2. Forward
        generated_ids, info_dict = self(
            batch_current_study_ids=batch['batch_current_study_ids'],
            all_images_tensor=batch['all_images_tensor'],
            sample_idx_map=batch['sample_idx_map'],
            history_idx_map=batch['history_idx_map'],
            view_pos_list=batch['view_pos_list'],
            is_valid_image_mask=batch['is_valid_image_mask'],
            indication_ids=indication_enc.input_ids,
            indication_mask=indication_enc.attention_mask,
            combined_history_ids=history_enc.input_ids,
            combined_history_mask=history_enc.attention_mask,
            combined_history_token_type_ids=history_enc.token_type_ids,
            target_ids=batch.get('target_ids'),
            batch_indications=raw_indications,
            batch_historical_delta_t=batch.get('batch_historical_delta_t'),
            batch_target_reports=None,
            mode='sample', do_sample=False
        )


        if self._collect_spatial and hasattr(self, '_last_sa_map') and self._last_sa_map is not None:
            import numpy as np, os
            save_dir = self.args.get('viz_save_dir', 'viz_output')
            os.makedirs(save_dir, exist_ok=True)

            sa = self._last_sa_map
            if torch.is_tensor(sa):
                sa = sa.detach().cpu().float().numpy()
            sa = np.asarray(sa)

            imgs = batch['all_images_tensor'].detach().cpu().float().numpy()
            smap = batch['sample_idx_map'].detach().cpu().numpy()
            hmap = batch['history_idx_map'].detach().cpu().numpy()
            vmask = batch['is_valid_image_mask'].detach().cpu().numpy()

            for i in range(batch_size):
                did = str(batch['batch_current_dicom_ids'][i])
                rows = [(k, int(hmap[k])) for k in range(len(smap))
                        if int(smap[k]) == i and bool(vmask[k])]
                rows.sort(key=lambda x: x[1])
                if not rows:
                    continue
                idxs = [k for k, _ in rows]
                labels = ['current' if h == 0 else f'prior{h}' for _, h in rows]

                np.savez_compressed(
                    os.path.join(save_dir, f'{did}.npz'),
                    sa=sa[idxs].astype(np.float16),
                    imgs=imgs[idxs].astype(np.float16),
                    labels=np.array(labels)
                )
            self._last_sa_map = None

        generated_reports = self.tokenizer.batch_decode(generated_ids, skip_special_tokens=True)
        generated_reports = [text.replace("[BOS]", "").replace("[EOS]", "").strip() for text in generated_reports]
        generated_reports = [text if len(text) > 0 else "..." for text in generated_reports]

        reference_reports = self.obtain_reference_reports(batch['batch_target_reports'])
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        end = time.time()
        self.time_sum += end - start
        self.test_sample_count += batch_size

        image_ids_for_metrics = [str(did) for did in batch['batch_current_dicom_ids']]

        if hasattr(self.test_metrics, 'report_logger'):
            self.test_metrics.report_logger.update(
                generated_reports,
                dicom_ids=image_ids_for_metrics,
                labels=reference_reports,
                alpha_trend=info_dict.get('alpha_trend'),
                gate_value=info_dict.get('gate_value'),
                alpha_sim=info_dict.get('alpha_sim'),
                alpha_chg=info_dict.get('alpha_chg')
            )

        self.test_metrics.f1chexbert_metrics.update(generated_reports, reference_reports, ids=image_ids_for_metrics)
        self.test_metrics.coco_metrics.update(generated_reports, reference_reports, ids=image_ids_for_metrics)
        self.test_metrics.radgraph_metrics.update(generated_reports, reference_reports, ids=image_ids_for_metrics)

        if batch_idx % self.args['print_step'] == 0:
            self.mylog.info(f"Test step {batch_idx}")


    def on_train_epoch_end(self):
        # Lightning synchronizes and resets this metric at the epoch boundary.
        # Manual compute/reset calls here can desynchronize DDP ranks.
        self.log('train_epoch_loss', self.val_metrics.train_loss, on_step=False, on_epoch=True, prog_bar=True)

        lr_g1 = self.optimizers().param_groups[0]['lr'] if len(self.optimizers().param_groups) > 0 else 'N/A'
        lr_g2 = self.optimizers().param_groups[1]['lr'] if len(self.optimizers().param_groups) > 1 else 'N/A'

        if self.trainer.is_global_zero:
            self.mylog.info(
                f"Epoch {self.current_epoch}, Train End, "
                f"lr_decoder={lr_g1}, lr_talon={lr_g2}\n" + "#" * 30
            )


    def on_validation_epoch_start(self):
        """Release cached allocations before autoregressive validation."""
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


    def on_validation_epoch_end(self):
        if self.trainer.sanity_checking:
            return

        self.val_metrics.report_logger.compute(self.current_epoch)
        self.val_metrics.report_logger.reset()

        scores = {}


        # --- RadGraph ---
        output = self.val_metrics.radgraph_metrics.compute()
        scores.update(output)
        self.val_metrics.radgraph_metrics.reset()

        # --- F1CheXbert ---
        output = self.val_metrics.f1chexbert_metrics.compute()
        scores.update(output)
        self.val_metrics.f1chexbert_metrics.reset()

        # --- COCO Metrics ---
        output = self.val_metrics.coco_metrics.compute()
        scores.update(output)
        self.val_metrics.coco_metrics.reset()

        scores['RB'] = scores.get('F1-Radgraph-partial', 0) + scores.get('chen_bleu_4', 0)
        scores['RC'] = scores.get('F1-Radgraph-partial', 0) + scores.get('chexbert_all_micro_f1', 0)
        scores['RCB'] = scores.get('F1-Radgraph-partial', 0) + scores.get('chen_bleu_4', 0) + scores.get('chexbert_all_micro_f1', 0)

        # 5. Logging
        self.log_dict({f'val_{k}': v for k, v in scores.items()},
            on_step=False, on_epoch=True,
            sync_dist=False)

        monitor_key = self.args['monitor_metric'].removeprefix('val_')
        monitor_score = scores.get(monitor_key, -1)
        if monitor_score > self.val_best_scores['best_monitor_metric']:
            self.val_best_scores = {"best_epoch": self.current_epoch, 'best_monitor_metric': monitor_score}

        if self.trainer.is_global_zero:
            metrics_item = '\n'.join([f'{k}: {v:.4f}' for k, v in scores.items()])
            self.mylog.info("#"*30 + f"\nEpoch {self.current_epoch}, Validation End\nBest Epoch: {self.val_best_scores['best_epoch']}, Best {self.args['monitor_metric']}: {self.val_best_scores['best_monitor_metric']:.4f}\nCurrent Metrics:\n{metrics_item}\n")


    def on_test_epoch_end(self):
        avg_time = self.time_sum / max(self.test_sample_count, 1)

        if self.trainer.is_global_zero:
            print(f"Total inference time: {self.time_sum:.2f}s, Average time per sample: {avg_time:.4f}s")
            self.mylog.info(f"Total inference time: {self.time_sum:.2f}s, Average time per sample: {avg_time:.4f}s")

        self.test_metrics.report_logger.compute(self.current_epoch)
        self.test_metrics.report_logger.reset()

        scores = {}


        # --- RadGraph ---
        output = self.test_metrics.radgraph_metrics.compute()
        scores.update(output)
        self.test_metrics.radgraph_metrics.reset()

        # --- F1CheXbert ---
        output = self.test_metrics.f1chexbert_metrics.compute()
        scores.update(output)
        self.test_metrics.f1chexbert_metrics.reset()

        # --- COCO Metrics ---
        output = self.test_metrics.coco_metrics.compute()
        scores.update(output)
        self.test_metrics.coco_metrics.reset()


        scores['RB'] = scores.get('F1-Radgraph-partial', 0) + scores.get('chen_bleu_4', 0)
        scores['RC'] = scores.get('F1-Radgraph-partial', 0) + scores.get('chexbert_all_micro_f1', 0)
        scores['RCB'] = scores.get('F1-Radgraph-partial', 0) + scores.get('chen_bleu_4', 0) + scores.get('chexbert_all_micro_f1', 0)

        self.log_dict({f'test_{k}': v for k, v in scores.items()}, on_step=False, on_epoch=True, sync_dist=True)

        if self.trainer.is_global_zero:
            print("\nTest Scores Summary:")
            import pprint
            pprint.pprint(scores)
            metrics_item = '\n'.join([f'{k}: {v:.4f}' for k, v in scores.items()])
            self.mylog.info("#"*30 + f"\nTest End. Final Metrics:\n{metrics_item}\n")


    def on_fit_start(self):
        """Ensure all metrics are on the correct GPU device before training/validation."""
        device = self.device

        self.val_metrics = self.val_metrics.to(device)

    def on_test_start(self):
        """Ensure all test metrics are on the correct GPU device."""
        device = self.device

        self.test_metrics = self.test_metrics.to(device)
