#!/bin/bash

job_name="TALON_finetune"
pretrain_checkpoint="PATH_TO_PRETRAIN_CHECKPOINT"

python main.py \
  --task finetune \
  --version "${job_name}" \
  --ann_path DataJSON/talon_mimic_cxr.json \
  --view_position_embed DataJSON/talon_view_embedding.json \
  --images_dir Datasets/files/mimic-cxr/images \
  --ckpt_zoo_dir DataJSON/checkpoints \
  --load "${pretrain_checkpoint}" \
  --max_length 100 \
  --max_history 5 \
  --pt_lr 5.0e-6 \
  --ft_lr 5.0e-5 \
  --decoder_lr 5.0e-5 \
  --batch_size 2 \
  --accumulate_grad_batches 8 \
  --epochs 50
