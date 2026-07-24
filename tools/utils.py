"""Command-line configuration, logging, and reproducibility helpers for TALON."""

import argparse
import datetime
import os
import random
import threading

import numpy as np
import torch
import yaml
from dateutil import tz


def str2bool(value):
    if value.lower() in ['yes', 'true', 't', '1']:
        return True
    elif value.lower() in ['no', 'false', 'f', '0']:
        return False
    else:
        raise argparse.ArgumentTypeError('Boolean value expected.')


def setup_arguments():
    parse = argparse.ArgumentParser(description="Train or evaluate TALON.")

    # Basic configuration
    parse.add_argument('--task', type=str, required=True,
                       choices=['pretrain', 'finetune', 'test'])
    # Data configuration
    parse.add_argument('--data_name', type=str, choices=['mimic_cxr'], default='mimic_cxr')
    parse.add_argument('--ann_path', type=str, help='Longitudinal MIMIC-CXR annotation JSON',
                       default='DataJSON/talon_mimic_cxr.json',
                       )
    parse.add_argument('--view_position_embed', type=str, help='JSON file mapping view positions to IDs',
                       default='DataJSON/talon_view_embedding.json'
                       )
    parse.add_argument('--images_dir', type=str, help='Root directory containing image folders (p10, p11, ...)',
                       default='Datasets/files/mimic-cxr/images'
                       )
    parse.add_argument('--max_length', type=int, default=100, help='Max sequence length for target report generation')
    parse.add_argument('--max_ffs_length', type=int, default=150, help='Max sequence length for FFS tokenization (Pretrain)')
    parse.add_argument('--num_workers', type=int, default=8)
    parse.add_argument('--is_save_checkpoint', type=str2bool, default='yes', help='Whether to save model checkpoints')
    # Stage 1 configuration
    parse.add_argument('--is_prior_scan', type=str2bool, default='yes',
                       help='Use prior images. Disabling this keeps textual context unless --use_prior_report is also disabled.')
    parse.add_argument('--weight_decay', type=float, default=0.1, help='Weight decay for optimizer')
    parse.add_argument('--dropout', type=float, default=0.2, help='Dropout probability')
    parse.add_argument('--contrastive_target', type=str, choices=['ffs', 'finding'], default='ffs',
                       help='Stage 1 target: factual serialization or complete findings')

    # Stage 2 configuration
    parse.add_argument('--freeze_finetune_text_encoder', type=str2bool, default='no', help='(Finetune) Freeze CXR-BERT during finetuning')
    parse.add_argument('--max_history', type=int, default=5,
                       help='Architectural history capacity. Keep this equal to the checkpoint value for test-time interventions.')
    parse.add_argument('--max_history_len', type=int, default=512,
                       help='Maximum token length for each encoded historical report.')
    parse.add_argument('--history_eval_limit', type=int, default=None,
                       help='Mask priors beyond the most recent K without changing checkpoint shapes (test-time safe).')
    parse.add_argument('--history_order', type=str, default='recent_first',
                       choices=['recent_first', 'shuffled'],
                       help='Order selected image priors by recency or by a deterministic per-study permutation.')
    parse.add_argument('--history_shuffle_seed', type=int, default=1219,
                       help='Seed for deterministic per-study history-order shuffling.')
    parse.add_argument('--use_prior_report', type=str2bool, default='yes',
                       help='Use the most recent prior report FS as textual context.')
    parse.add_argument('--use_indication', type=str2bool, default='yes',
                       help='Use the clinical indication as textual context.')

    # Checkpoint configuration
    parse.add_argument('--ckpt_zoo_dir', type=str,
                       default='DataJSON/checkpoints',
                       help='Directory containing pre-trained models and metric tools')
    # Model architecture configuration
    parse.add_argument('--text_encoder_num_layers', type=int, default=6, help='Number of layers for CXR-BERT encoder')
    parse.add_argument('--num_heads', type=int, default=8, help='Number of attention heads')
    parse.add_argument('--hidden_size', type=int, default=768,
                       help='Unified hidden dimension for TALON projection and fusion modules')

    # Trainer configuration
    parse.add_argument('--pt_lr', type=float, default=5.0e-6, help='Learning rate for pre-trained parameters')
    parse.add_argument('--ft_lr', type=float, default=5.0e-5, help='Learning rate for fine-tuning parameters')
    parse.add_argument('--decoder_lr', type=float, default=5e-5, help='Learning rate for LLM decoder')
    parse.add_argument('--label_smoothing', type=float, default=0.0, help='(Finetune) Label smoothing factor for CrossEntropyLoss. 0.0 means no smoothing.')
    parse.add_argument('--temp', type=float, default=0.5, help='Temperature for global alignment loss')
    parse.add_argument('--monitor_metric', type=str, default='RCB',
                       help='Metric to monitor for saving best checkpoint (e.g., val_epoch_loss, val_RCB)')
    parse.add_argument('--epochs', type=int, default=50)
    parse.add_argument('--batch_size', type=int, default=2, help='Batch size per GPU')
    parse.add_argument('--resume', type=str, default=None, help='Path to checkpoint to resume training from')
    parse.add_argument('--load', type=str, default=None, help='Path to pre-trained checkpoint to load weights from (e.g., Stage 1 ckpt for Stage 2)')
    parse.add_argument('--test_ckpt_path', type=str, default=None, help='Path to checkpoint for testing')
    parse.add_argument('--version', type=str, default='TALON', help='Experiment version name')
    parse.add_argument('--accumulate_grad_batches', type=int, default=2, help='Number of steps for gradient accumulation.')
    # Generation configuration
    parse.add_argument('--num_beams', type=int, default=3, help='Beam size for report generation')

    # Metric checkpoint configuration
    parse.add_argument('--chexbert_path', type=str, default='chexbert.pth', help='CheXbert checkpoint filename (in ckpt_zoo_dir)')
    parse.add_argument('--bert_path', type=str, default='bert-base-uncased', help='BERT model name/path for metrics (in ckpt_zoo_dir or HF)')
    parse.add_argument(
        '--radgraph_path',
        type=str,
        default='DataJSON/checkpoints/physionet.org/files/radgraph/1.0.0/models/model_checkpoint/extracted_model',
        help='Local RadGraph archive/extracted model; downloaded automatically when absent',
    )
    # Backbone checkpoint configuration
    parse.add_argument('--rad_dino_path', type=str, default='microsoft/rad-dino', help='RAD-DINO model name/path (in ckpt_zoo_dir or HF)')
    parse.add_argument('--cxr_bert_path', type=str, default='microsoft/BiomedVLP-CXR-BERT-specialized', help='CXR-BERT model name/path (in ckpt_zoo_dir or HF)')
    parse.add_argument('--decoder_type', type=str, default='gpt', choices=['gpt'],
                       help='Decoder family used by the released TALON implementation')
    parse.add_argument(
        '--decoder_path',
        type=str,
        default='distilbert/distilgpt2',
        help='Local path or Hugging Face identifier for the text decoder',
    )
    parse.add_argument('--cvt2distilgpt2_path', type=str,
                       default='DataJSON/checkpoints/cvt_21_to_distilgpt2/epoch=8-val_chen_cider=0.425092.ckpt',
                       help='Clinical-GPT2 initialization checkpoint for the reported baseline')

    # Implementation configuration
    parse.add_argument('--seed', type=int, default=1219, help='Random seed')
    parse.add_argument('--num_gpus', type=int, default=1, help='Number of GPUs to use')
    parse.add_argument('--limit_test_batches', type=float, default=1.0,
                       help='Fraction of test batches to run; values below 1 are intended for smoke tests.')
    parse.add_argument('--entropy_weight', type=float, default=0.0,
                       help='Weight for entropy regularization to prevent attention collapse')
    # Result configuration
    parse.add_argument('--exp_dir_trial', type=str, default='results', help='Base directory for experiment results')
    parse.add_argument('--print_step', type=int, default=500, help='Frequency of printing logs within an epoch')
    parse.add_argument('--length_penalty', type=float, default=2.0,
                       help='Beam-search length penalty')
    parse.add_argument('--no_repeat_ngram_size', type=int, default=3,
                       help='Size of repeated n-grams blocked during generation; 0 disables blocking')
    parse.add_argument('--min_length', type=int, default=50,
                       help='Minimum number of generated tokens')
    parse.add_argument('--repetition_penalty', type=float, default=1.0,
                       help='Token repetition penalty')
    parse.add_argument('--abl_anchor', type=str, default='p0', choices=['p0', 'none'],
                       help='Prior-report anchor ablation')
    parse.add_argument('--abl_fusion', type=str, default='attention', choices=['attention', 'none', 'concat'],
                       help='Cross-modal fusion mode; legacy "concat" bypasses CMCF and is equivalent to "none".')
    parse.add_argument('--abl_dual', type=str, default='both', choices=['both', 'chg', 'sim', 'none'],
                       help='Temporal-stream ablation')
    parse.add_argument(
        '--abl_chg_no_indication',
        type=str,
        choices=['yes', 'no'],
        default='no',
        help=(
            'Exclude indication from the change-channel query. The default "no" '
            'keeps indication enabled.'
        ),
    )
    parse.add_argument('--pure_chg', type=str, choices=['yes', 'no'], default='no',
                       help='Use only the change selector and gate-free change stream')
    parse.add_argument('--pure_sim', type=str, choices=['yes', 'no'], default='no',
                       help='Use only the similarity selector and gate-free similarity stream')
    parse.add_argument('--alpha_intervention', type=str, default='learned',
                       choices=['learned', 'uniform', 'most_recent', 'permuted'],
                       help='Apply a synchronized test-time intervention to final, similarity, and change prior weights.')
    parse.add_argument('--alpha_intervention_seed', type=int, default=1219,
                       help='Seed for deterministic per-study alpha permutation.')
    parse.add_argument('--history_fusion_mode', type=str, default='dual',
                       choices=['dual', 'mean', 'shared'],
                       help='Temporal fusion architecture. Mean and shared are training baselines and should be retrained.')
    parse.add_argument('--stage2_fusion_init', type=str, default='matching_stage1',
                       choices=['matching_stage1', 'fresh_stage2'],
                       help='Initialize Stage 2 fusion from a matching Stage 1 checkpoint, or initialize a new mean/shared fusion while reusing the common Stage 1 weights.')
    parse.add_argument('--stage2_channel_init', type=str, default='matching_stage1',
                       choices=['matching_stage1', 'full_stage1'],
                       help='Use a matching Stage 1 channel profile, or explicitly reuse Full Stage 1 for a Stage 2-only channel ablation.')
    parse.add_argument('--use_history_alignment', type=str2bool, default='yes',
                       help='Apply current-conditioned cross-attention alignment to every prior.')
    parse.add_argument('--use_temporal_embeddings', type=str2bool, default='yes',
                       help='Use learned history-position and elapsed-time embeddings.')
    parse.add_argument('--viz_save_dir', type=str, default='viz_output',
                       help='Directory for spatial visualization arrays')
    parse.add_argument('--save_visualizations', type=str2bool, default='no',
                       help='Save per-study spatial arrays during test; disabled by default because a full run uses about 11 GB.')

    args = parse.parse_args()
    args = vars(args)

    if args['max_history'] < 1:
        parse.error('--max_history must be at least 1; use --is_prior_scan no for an image-history ablation.')
    if args['max_history_len'] < 1:
        parse.error('--max_history_len must be at least 1.')
    if args['batch_size'] < 1:
        parse.error('--batch_size must be at least 1.')
    if args['accumulate_grad_batches'] < 1:
        parse.error('--accumulate_grad_batches must be at least 1.')
    if args['num_gpus'] < 1:
        parse.error('--num_gpus must be at least 1.')
    if args['max_length'] < 1:
        parse.error('--max_length must be at least 1.')
    if args['min_length'] < 0 or args['min_length'] > args['max_length']:
        parse.error('--min_length must be between 0 and --max_length.')
    if args['num_beams'] < 1:
        parse.error('--num_beams must be at least 1.')
    if args['task'] == 'finetune' and args['load'] is None and args['resume'] is None:
        parse.error('--task finetune requires either --load (Stage 1) or --resume (Stage 2).')
    if args['history_eval_limit'] is not None:
        if args['history_eval_limit'] < 0 or args['history_eval_limit'] > args['max_history']:
            parse.error('--history_eval_limit must be between 0 and --max_history.')
    if args['pure_chg'] == 'yes' and args['pure_sim'] == 'yes':
        parse.error('--pure_chg and --pure_sim are mutually exclusive.')
    if args['decoder_type'] != 'gpt':
        parse.error('The released TALON forward path supports only --decoder_type gpt.')
    if args['pure_chg'] == 'yes':
        if args['abl_dual'] != 'chg':
            parse.error('--pure_chg yes requires --abl_dual chg.')
        if args['history_fusion_mode'] != 'dual':
            parse.error('--pure_chg yes requires --history_fusion_mode dual.')
    if args['pure_sim'] == 'yes':
        if args['abl_dual'] != 'sim':
            parse.error('--pure_sim yes requires --abl_dual sim.')
        if args['history_fusion_mode'] != 'dual':
            parse.error('--pure_sim yes requires --history_fusion_mode dual.')
    if args['stage2_fusion_init'] == 'fresh_stage2':
        if args['task'] != 'finetune':
            parse.error('--stage2_fusion_init fresh_stage2 is only valid for --task finetune.')
        if args['history_fusion_mode'] not in ('mean', 'shared'):
            parse.error('--stage2_fusion_init fresh_stage2 requires --history_fusion_mode mean or shared.')
    if args['stage2_channel_init'] == 'full_stage1':
        if args['task'] != 'finetune':
            parse.error('--stage2_channel_init full_stage1 is only valid for --task finetune.')
        if args['history_fusion_mode'] != 'dual' or args['abl_dual'] == 'both':
            parse.error('--stage2_channel_init full_stage1 requires a non-full dual-mode Stage 2 channel ablation.')
    for path_key in ('resume', 'load', 'test_ckpt_path'):
        path = args[path_key]
        if path is not None and not os.path.isfile(path):
            parse.error(f'--{path_key} does not exist or is not a file: {path}')
    if args['task'] == 'test' and args['test_ckpt_path'] is None:
        parse.error('--test_ckpt_path is required for --task test.')
    for path_key in ('ann_path', 'view_position_embed'):
        if not os.path.isfile(args[path_key]):
            parse.error(f'--{path_key} does not exist or is not a file: {args[path_key]}')
    if not os.path.isdir(args['images_dir']):
        parse.error(f"--images_dir does not exist or is not a directory: {args['images_dir']}")

    now = datetime.datetime.now(tz.tzlocal())
    extension = now.strftime("%Y_%m_%d_%H")
    args['device'] = 'cuda' if torch.cuda.is_available() else 'cpu'
    args['exp_dir_trial'] = os.path.join(args["exp_dir_trial"], args["data_name"], args["task"], f'{args["version"]}_{extension}')
    os.makedirs(args['exp_dir_trial'], exist_ok=True)

    logger = SetLogger(
        os.path.join(args["exp_dir_trial"], f'log_{extension}.log'),
        mode='a',
    )

    if args['ckpt_zoo_dir'] and not os.path.isdir(args['ckpt_zoo_dir']):
        logger.info(f"Warning: Checkpoint zoo directory not found: {args['ckpt_zoo_dir']}")

    candi_list = ['chexbert_path', 'radgraph_path', "bert_path", "cxr_bert_path",
                  "decoder_path", "rad_dino_path"]
    for candi in candi_list:
        value = args[candi]
        if value is None or os.path.exists(value):
            continue
        if args['ckpt_zoo_dir'] and not os.path.isabs(value):
            local_candidates = [
                os.path.join(args['ckpt_zoo_dir'], value),
                os.path.join(args['ckpt_zoo_dir'], os.path.basename(value)),
            ]
            local_path = next(
                (path for path in local_candidates if os.path.exists(path)),
                None,
            )
            if local_path is not None:
                args[candi] = local_path
            elif '/' not in value:
                logger.info(
                    f"Warning: Checkpoint/tool '{value}' was not found in "
                    f"'{args['ckpt_zoo_dir']}'. The original identifier will be used."
                )
    if args['task'] in ('finetune', 'test') and not os.path.isfile(args['chexbert_path']):
        parse.error(
            'CheXbert is required for Stage 2 validation/testing, but its checkpoint '
            f"was not found: {args['chexbert_path']}"
        )

    args['monitor_mode'] = 'max'
    if args['task'] == 'pretrain':
        args['monitor_mode'] = 'min'
        args['monitor_metric'] = 'val_epoch_loss'
    elif 'val_' not in args['monitor_metric']:
        args['monitor_metric'] = f"val_{args['monitor_metric']}"

    checkpoint_dir = os.path.join(args['exp_dir_trial'], 'checkpoint')
    os.makedirs(checkpoint_dir, exist_ok=True)
    args['checkpoint_dir'] = checkpoint_dir
    args['time'] = extension

    config_dir = os.path.join(args['exp_dir_trial'], "configs")
    os.makedirs(config_dir, exist_ok=True)
    file_name = os.path.join(config_dir, f"config_{extension}.yaml")
    print(f'Configuration parameters saved to: {file_name}')
    try:
        with open(file_name, 'w', encoding='utf-8') as file:
            yaml.dump(args, file, default_flow_style=False, sort_keys=False)
    except OSError as error:
        logger.info(f"Error saving config file: {error}")

    return args, logger


def setup_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class SetLogger:
    def __init__(self, filepath, mode='a', lock=None):
        self.filepath = filepath
        if mode not in ['w', 'a']:
            raise ValueError("Mode must be 'w' or 'a'")
        self.mode = mode
        self.lock = lock or threading.Lock()
        try:
            self.file = open(self.filepath, self.mode, encoding='utf-8')
        except OSError as error:
            print(f"Failed to open log file: {error}")
            raise

    def info(self, message):
        with self.lock:
            try:
                self.file.write(f"[{datetime.datetime.now()}] {message}\n")
                self.file.flush()
            except OSError as error:
                print(f"Failed to write to log file: {error}")

    def __del__(self):
        try:
            if hasattr(self, 'file') and self.file and not self.file.closed:
                self.file.close()
        except OSError as error:
            print(f"Failed to close log file: {error}")
