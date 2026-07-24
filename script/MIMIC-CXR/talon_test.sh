#!/bin/bash

job_name="TALON_test"
talon_checkpoint="PATH_TO_FINETUNED_TALON_CHECKPOINT"

python main.py \
  --task test \
  --version "${job_name}" \
  --ann_path DataJSON/talon_mimic_cxr.json \
  --view_position_embed DataJSON/talon_view_embedding.json \
  --images_dir Datasets/files/mimic-cxr/images \
  --ckpt_zoo_dir DataJSON/checkpoints \
  --test_ckpt_path "${talon_checkpoint}" \
  --max_length 100 \
  --is_save_checkpoint no \
  --max_history 5 \
  --pt_lr 5.0e-6 \
  --ft_lr 5.0e-5 \
  --decoder_lr 5.0e-5 \
  --batch_size 8 \
  --epochs 1
