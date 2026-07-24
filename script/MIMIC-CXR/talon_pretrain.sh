#!/bin/bash

job_name="TALON_pretrain"

python main.py \
  --task pretrain \
  --version "${job_name}" \
  --ann_path DataJSON/talon_mimic_cxr.json \
  --view_position_embed DataJSON/talon_view_embedding.json \
  --images_dir Datasets/files/mimic-cxr/images \
  --ckpt_zoo_dir DataJSON/checkpoints \
  --weight_decay 0.05 \
  --dropout 0.1 \
  --temp 0.2 \
  --max_history 5 \
  --pt_lr 5.0e-5 \
  --ft_lr 5.0e-5 \
  --decoder_lr 5.0e-6 \
  --batch_size 32 \
  --accumulate_grad_batches 4 \
  --epochs 30
