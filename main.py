"""Train and evaluate TALON on longitudinal MIMIC-CXR data."""

import os

import torch
from tools.dataset.dataset_cxr import (
    MIMICCXRFinetuneCollator,
    MIMICCXRFinetuneDataset,
    MIMICCXRPretrainCollator,
    MIMICCXRPretrainDataset,
)
from pytorch_lightning.loggers import CSVLogger
import pytorch_lightning as pl
from transformers import AutoTokenizer, AutoImageProcessor
from pytorch_lightning import seed_everything
from pytorch_lightning.strategies import DDPStrategy

from models.talon import Finetune, Pretrain
from tools.utils import setup_arguments, setup_seed


os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
torch.set_float32_matmul_precision('medium')


class MIMICCXRDataModule(pl.LightningDataModule):
    def __init__(self, args, tokenizer=None, processor=None):
        super().__init__()
        self.args = args
        self.tokenizer = tokenizer
        self.processor = processor

    def setup(self, stage=None):
        if self.args['task'] in ['finetune', 'test']:
            if stage == 'fit' or stage is None:
                self.train_set = MIMICCXRFinetuneDataset(
                    self.args, split='train', tokenizer=self.tokenizer, processor=self.processor
                )
                self.val_set = MIMICCXRFinetuneDataset(
                    self.args, split='validate', tokenizer=self.tokenizer, processor=self.processor
                )

            if stage == 'test' or stage is None:
                self.test_set = MIMICCXRFinetuneDataset(
                    self.args, split='test', tokenizer=self.tokenizer, processor=self.processor
                )

        elif self.args['task'] == 'pretrain':
            if stage == 'fit' or stage is None:
                self.train_set = MIMICCXRPretrainDataset(
                    self.args, split='train', processor=self.processor
                )
                self.val_set = MIMICCXRPretrainDataset(
                    self.args, split='validate', processor=self.processor
                )

    def train_dataloader(self):
        return self._get_dataloader(self.train_set, shuffle=True, is_train=True)

    def val_dataloader(self):
        return self._get_dataloader(self.val_set, shuffle=False, is_train=False)

    def test_dataloader(self):
        return self._get_dataloader(self.test_set, shuffle=False, is_train=False)

    def _get_dataloader(self, dataset, shuffle, is_train=True):
        if self.args['task'] in ['finetune', 'test']:
            collate_fn = MIMICCXRFinetuneCollator(self.args, processor=self.processor)
        else:
            collate_fn = MIMICCXRPretrainCollator(self.args, processor=self.processor)

        current_batch_size = self.args['batch_size'] if (
            is_train or self.args['task'] in ['pretrain', 'test']
        ) else 1

        return torch.utils.data.DataLoader(
            dataset,
            batch_size=current_batch_size,
            shuffle=shuffle,
            num_workers=self.args['num_workers'],
            collate_fn=collate_fn,
            pin_memory=True,
            persistent_workers=True if self.args['num_workers'] > 0 else False,
            drop_last=is_train
        )


def main():
    print("start main...")
    args, logger = setup_arguments()
    setup_seed(args['seed'])
    seed_everything(args['seed'])
    torch.use_deterministic_algorithms(True, warn_only=True)

    if args['is_save_checkpoint']:
        checkpoint_callback = pl.callbacks.ModelCheckpoint(
            save_top_k=3,
            verbose=False,
            monitor=args['monitor_metric'],
            mode=args['monitor_mode'],
            save_last=True,
            save_weights_only=False,
            dirpath=args['checkpoint_dir'],
            filename='{epoch:02d}-{step:06d}-{' + args['monitor_metric'] + ':.4f}'
        )
    else:
        checkpoint_callback = pl.callbacks.ModelCheckpoint(
            save_top_k=0,
            save_last=False
        )

    earlystop_callback = pl.callbacks.EarlyStopping(
        monitor=args["monitor_metric"],
        patience=10,
        verbose=False,
        mode=args['monitor_mode']
    )

    lr_callback = pl.callbacks.LearningRateMonitor(logging_interval="step")
    callbacks = [checkpoint_callback, lr_callback, earlystop_callback]

    model_path = args['decoder_path']

    print(f"Loading GPT tokenizer from: {model_path}")

    gpt_tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        use_fast=True
    )

    special_tokens_dict = {
        'pad_token': '[PAD]',
        'bos_token': '[BOS]',
        'eos_token': '[EOS]',
        'additional_special_tokens': ['[NHPR]'],
    }
    gpt_tokenizer.add_special_tokens(special_tokens_dict)
    print(
        "  [Config] Added [PAD], [BOS], [EOS], and [NHPR]. "
        f"Vocabulary size: {len(gpt_tokenizer)}"
    )

    gpt_tokenizer.padding_side = "right"

    print("-" * 30)
    print(f"  - Pad Token: {gpt_tokenizer.pad_token} (ID: {gpt_tokenizer.pad_token_id})")
    print(f"  - BOS Token: {gpt_tokenizer.bos_token} (ID: {gpt_tokenizer.bos_token_id})")
    print(f"  - EOS Token: {gpt_tokenizer.eos_token} (ID: {gpt_tokenizer.eos_token_id})")
    print(f"  - Decoder vocabulary size: {len(gpt_tokenizer)}")
    print("-" * 30)

    # 2. Encoder Tokenizer (CXR-BERT)
    print(f"Loading CXR-BERT tokenizer from: {args['cxr_bert_path']}")
    cxr_tokenizer = AutoTokenizer.from_pretrained(args['cxr_bert_path'], trust_remote_code=True)

    cxr_special_tokens = {'additional_special_tokens': ['[NHI]', '[NHPR]']}
    cxr_tokenizer.add_special_tokens(cxr_special_tokens)

    print(f"Loading RadDINO Image Processor from: {args['rad_dino_path']}")
    image_processor = AutoImageProcessor.from_pretrained(args['rad_dino_path'])

    params = ''
    for key, value in args.items():
        params += f'{key}:\t{value}\n'
    logger.info(params)


    csv_logger = CSVLogger(
        save_dir=args['exp_dir_trial'],
        name="csv_logs",
        version=args['version']
    )

    loggers_list = [csv_logger]

    if args.get('num_gpus', 1) > 1:
        dist_strategy = DDPStrategy(find_unused_parameters=True)
    else:
        dist_strategy = "auto"


    trainer = pl.Trainer(
        accelerator="gpu",
        devices=args["num_gpus"],
        precision="bf16-mixed",
        strategy=dist_strategy,
        accumulate_grad_batches=args['accumulate_grad_batches'],
        gradient_clip_val=0.5,
        max_epochs=args['epochs'],
        limit_train_batches=1.0,
        limit_val_batches=1.0,
        limit_test_batches=args['limit_test_batches'],
        check_val_every_n_epoch=1,
        sync_batchnorm=False,
        logger=loggers_list,
        callbacks=callbacks,
        log_every_n_steps=50,
        enable_model_summary=True,
        profiler="simple",
        deterministic="warn",
        benchmark=False,
    )


    if args['task'] == 'pretrain':
        print("Initializing PRETRAIN model...")
        model = Pretrain(args, tokenizer=gpt_tokenizer, cxr_tokenizer=cxr_tokenizer, logger=logger)

        dm = MIMICCXRDataModule(args, tokenizer=None, processor=image_processor)

        if args['resume'] is not None:
            print(f"Resuming Pretrain from {args['resume']}...")
            trainer.fit(model=model, datamodule=dm, ckpt_path=args['resume'])
        else:
            trainer.fit(model=model, datamodule=dm)

    elif args['task'] == 'finetune':
        print("Initializing FINETUNE model...")
        model = Finetune(args, tokenizer=gpt_tokenizer, cxr_tokenizer=cxr_tokenizer, logger=logger)

        dm = MIMICCXRDataModule(args, tokenizer=gpt_tokenizer, processor=image_processor)

        if args['resume'] is not None:
            print(f"Resuming Finetune from {args['resume']}...")
            trainer.fit(model=model, datamodule=dm, ckpt_path=args['resume'])
        else:
            if args['load'] is not None:
                print(f"Loading Pretrain weights from {args['load']}...")
                checkpoint = torch.load(args['load'], map_location='cpu')
                state_dict = checkpoint['state_dict'] if 'state_dict' in checkpoint else checkpoint
                fresh_stage2_fusion = args.get('stage2_fusion_init') == 'fresh_stage2'
                full_stage1_channel = args.get('stage2_channel_init') == 'full_stage1'

                checkpoint_args = checkpoint.get('hyper_parameters', {}).get('args')
                if checkpoint_args is not None:
                    transfer_config_keys = [
                        'contrastive_target',
                        'max_history',
                        'abl_dual',
                        'pure_chg',
                        'pure_sim',
                        'abl_chg_no_indication',
                        'history_fusion_mode',
                        'use_history_alignment',
                        'use_temporal_embeddings',
                    ]
                    config_mismatches = []
                    for key in transfer_config_keys:
                        if key not in checkpoint_args or key not in args:
                            continue
                        if checkpoint_args[key] == args[key]:
                            continue
                        if fresh_stage2_fusion and key == 'history_fusion_mode':
                            print(
                                "[Stage 2 fusion ablation] Reusing common Stage 1 weights "
                                f"while changing history_fusion_mode: {checkpoint_args[key]!r} "
                                f"-> {args[key]!r}."
                            )
                            continue
                        if full_stage1_channel and key in {'abl_dual', 'pure_chg', 'pure_sim'}:
                            full_value = 'both' if key == 'abl_dual' else 'no'
                            if checkpoint_args[key] != full_value:
                                config_mismatches.append(
                                    f"{key}: requested Full Stage 1 reuse, but checkpoint has "
                                    f"{checkpoint_args[key]!r} instead of {full_value!r}"
                                )
                            else:
                                print(
                                    "[Stage 2 channel ablation] Reusing Full Stage 1 "
                                    f"while changing {key}: {checkpoint_args[key]!r} -> {args[key]!r}."
                                )
                            continue
                        config_mismatches.append(
                            f"{key}: Stage 1={checkpoint_args[key]!r}, Stage 2={args[key]!r}"
                        )
                    if config_mismatches:
                        details = "\n  - ".join(config_mismatches)
                        raise RuntimeError(
                            "Stage 1 checkpoint configuration does not match Stage 2:\n  - "
                            + details
                        )
                    if fresh_stage2_fusion:
                        print(
                            "Stage 1 common configuration matches; the Stage 2 "
                            f"{args['history_fusion_mode']} fusion will be initialized fresh."
                        )
                    elif full_stage1_channel:
                        print(
                            "Full Stage 1 weights will initialize an explicitly Stage 2-only "
                            "channel ablation."
                        )
                    else:
                        print("Stage 1 checkpoint configuration matches the Stage 2 baseline.")
                else:
                    print(
                        "Warning: Stage 1 checkpoint has no saved argument metadata; "
                        "only tensor compatibility can be audited."
                    )

                model_dict = model.state_dict()
                stitch_keys = ['temp_pos_embed', 'time_bucket_embed.weight']
                pretrained_dict = {}
                shape_mismatches = []
                for key, ckpt_param in state_dict.items():
                    if key not in model_dict:
                        continue

                    model_param = model_dict[key]
                    if ckpt_param.shape == model_param.shape:
                        pretrained_dict[key] = ckpt_param
                        continue

                    if key not in stitch_keys or ckpt_param.ndim != model_param.ndim:
                        shape_mismatches.append(
                            f"{key}: checkpoint {tuple(ckpt_param.shape)} != model {tuple(model_param.shape)}"
                        )
                        continue

                    if ckpt_param.shape[1:] != model_param.shape[1:]:
                        shape_mismatches.append(
                            f"{key}: checkpoint {tuple(ckpt_param.shape)} != model {tuple(model_param.shape)}"
                        )
                        continue

                    num_to_copy = min(ckpt_param.shape[0], model_param.shape[0])
                    stitched_tensor = model_param.clone()
                    stitched_tensor[:num_to_copy].copy_(ckpt_param[:num_to_copy])
                    pretrained_dict[key] = stitched_tensor
                    print(
                        f"Adapted {key}: checkpoint {tuple(ckpt_param.shape)} -> "
                        f"model {tuple(model_param.shape)} (copied {num_to_copy} rows)."
                    )

                if shape_mismatches:
                    details = "\n  - ".join(shape_mismatches[:20])
                    raise RuntimeError(
                        "Stage 1 checkpoint contains incompatible shared parameter shapes:\n  - "
                        + details
                    )

                critical_prefixes = [
                    'common_adapter.',
                    'common_ln.',
                    'layer_fusion.',
                ]
                fusion_mode = args.get('history_fusion_mode', 'dual')
                if fusion_mode == 'dual':
                    critical_prefixes.extend([
                        'history_selector.',
                        'delta_proj.',
                        'stable_proj.',
                        'change_cross_attn.',
                        'change_attn_ln.',
                    ])
                    critical_exact = {'gamma_chg', 'gamma_sim'}
                elif fusion_mode == 'shared' and not fresh_stage2_fusion:
                    critical_prefixes.append('shared_history_selector.')
                    critical_exact = {'gamma_shared'}
                elif fusion_mode == 'mean' and not fresh_stage2_fusion:
                    critical_exact = {'gamma_shared'}
                else:
                    critical_exact = set()

                if args.get('use_history_alignment', True):
                    critical_prefixes.append('align_attn.')
                if args.get('use_temporal_embeddings', True):
                    critical_exact.update({'temp_pos_embed', 'time_bucket_embed.weight'})
                critical_exact.add('null_history_embed')

                critical_model_keys = {
                    key for key in model_dict
                    if key in critical_exact
                    or any(key.startswith(prefix) for prefix in critical_prefixes)
                }
                missing_critical = sorted(critical_model_keys - pretrained_dict.keys())
                if missing_critical:
                    raise RuntimeError(
                        "Stage 1 checkpoint is missing required longitudinal weights. "
                        f"Examples: {missing_critical[:20]}"
                    )

                incompatible = model.load_state_dict(pretrained_dict, strict=False)
                checkpoint_only = sorted(set(state_dict) - set(model_dict))

                print("Pretraining weights loaded successfully.")
                print(f"   - Loaded {len(pretrained_dict)} shared parameter tensors.")
                print(f"   - Ignored {len(checkpoint_only)} Stage 1-only tensors.")
                print(f"   - Initialized {len(incompatible.missing_keys)} Stage 2-only tensors.")
                if fresh_stage2_fusion:
                    print(
                        "   - Fresh Stage 2 fusion initialization: "
                        f"{args['history_fusion_mode']} (shared Stage 1 representation retained)."
                    )
                if incompatible.unexpected_keys:
                    raise RuntimeError(
                        "Unexpected keys remained after Stage 1 checkpoint filtering: "
                        f"{incompatible.unexpected_keys[:20]}"
                    )
                print("   - Required longitudinal modules passed the transfer audit.")

            print("Starting Finetune training...")
            trainer.fit(model=model, datamodule=dm)

    else:  # test
        print("Initializing TEST model...")
        model = Finetune(args, tokenizer=gpt_tokenizer, cxr_tokenizer=cxr_tokenizer, logger=logger)

        dm = MIMICCXRDataModule(args, tokenizer=gpt_tokenizer, processor=image_processor)

        trainer.test(model=model, datamodule=dm, ckpt_path=args['test_ckpt_path'])


if __name__ == '__main__':
    main()
