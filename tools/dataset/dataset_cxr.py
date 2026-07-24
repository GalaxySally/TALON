"""MIMIC-CXR datasets and collators for TALON."""

import os
import json
import hashlib
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from typing import List, Dict, Tuple, Any
from torchvision.transforms.functional import to_tensor
from torch.nn.utils.rnn import pad_sequence


def _stable_history_seed(sample_key: Any, base_seed: int) -> int:
    """Return a process-independent seed for deterministic history shuffling."""
    digest = hashlib.sha256(f"{base_seed}:{sample_key}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], byteorder="big", signed=False)


def _stable_numeric_id(value: Any, fallback: int) -> int:
    """Return a deterministic numeric identifier suitable for distributed gathers."""
    if value is None or value == "":
        return fallback
    try:
        return int(value) % 100_000_000
    except (TypeError, ValueError):
        digest = hashlib.sha256(str(value).encode("utf-8")).digest()
        return int.from_bytes(digest[:8], byteorder="big", signed=False) % 100_000_000


def _elapsed_days(value: Any, default: int = -1) -> int:
    """Normalize elapsed-day metadata while rejecting non-finite values."""
    try:
        days = float(value)
    except (TypeError, ValueError):
        return default
    if not np.isfinite(days):
        return default
    return int(days)


def select_history_studies(
    historical_studies: List[Dict[str, Any]],
    args: Dict[str, Any],
    sample_key: Any,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Select runtime priors while preserving the canonical recency ordering.

    The first returned list is always sorted from most to least recent and is
    used for the prior-report anchor. The second list applies image-history
    masking and optional deterministic order shuffling.
    """
    canonical = [study for study in historical_studies if isinstance(study, dict)]
    canonical.sort(
        key=lambda study: _elapsed_days(study.get("delta_t_days"), default=999_999)
    )

    max_history = int(args.get("max_history", 5))
    if max_history < 1:
        raise ValueError("max_history must be at least 1")
    selected = canonical[:max_history]

    history_limit = args.get("history_eval_limit")
    if history_limit is not None:
        history_limit = max(0, min(int(history_limit), max_history))
        selected = selected[:history_limit]

    if not args.get("is_prior_scan", True):
        selected = []

    if args.get("history_order", "recent_first") == "shuffled" and len(selected) > 1:
        rng = np.random.default_rng(
            _stable_history_seed(sample_key, int(args.get("history_shuffle_seed", 1219)))
        )
        permutation = rng.permutation(len(selected))
        selected = [selected[index] for index in permutation]

    return canonical, selected

def extract_best_view_image(view_dict, preferred_view=None):
    """Select one image, preferring the matched projection and then PA/AP views."""
    view_dict_upper = {str(k).upper(): v for k, v in view_dict.items()}

    if preferred_view is not None:
        pref_view_upper = str(preferred_view).upper()
        if pref_view_upper in view_dict_upper and len(view_dict_upper[pref_view_upper]) > 0:
            return view_dict_upper[pref_view_upper][0], pref_view_upper

    if 'PA' in view_dict_upper and len(view_dict_upper['PA']) > 0:
        return view_dict_upper['PA'][0], "PA"
    elif 'AP' in view_dict_upper and len(view_dict_upper['AP']) > 0:
        return view_dict_upper['AP'][0], "AP"
    elif 'LATERAL' in view_dict_upper and len(view_dict_upper['LATERAL']) > 0:
        return view_dict_upper['LATERAL'][0], "LATERAL"
    elif 'LL' in view_dict_upper and len(view_dict_upper['LL']) > 0:
        return view_dict_upper['LL'][0], "LL"
    else:
        for vp_key, img_list in view_dict_upper.items():
            if len(img_list) > 0:
                return img_list[0], vp_key
    return None, None


class MIMICCXRPretrainDataset(Dataset):
    """Stage 1 dataset with one current image and up to ``max_history`` priors."""
    def __init__(self, args: Dict, split: str, processor=None):
        self.args = args
        self.split = split
        self.ann_path = args['ann_path']
        self.images_dir = args['images_dir']
        self.processor = processor

        try:
             if hasattr(processor, 'size') and isinstance(processor.size, dict):
                if 'shortest_edge' in processor.size:
                    self.img_h = self.img_w = processor.size['shortest_edge']
                elif 'height' in processor.size and 'width' in processor.size:
                    self.img_h, self.img_w = processor.size['height'], processor.size['width']
                else:
                    self.img_h, self.img_w = 224, 224
             elif hasattr(processor, 'config') and hasattr(processor.config, 'image_size'):
                 self.img_h = self.img_w = processor.config.image_size
             else:
                 self.img_h, self.img_w = 224, 224
        except Exception:
            self.img_h, self.img_w = 224, 224

        self.placeholder_img = torch.zeros((3, self.img_h, self.img_w))

        try:
            with open(self.ann_path, 'r', encoding='utf-8') as f:
                ann_data = json.load(f)
        except Exception as e:
            raise IOError(f"Error reading annotation file: {e}")

        if split == 'validate' and 'validate' not in ann_data:
            if 'val' in ann_data: split = 'val'
        elif split == 'val' and 'val' not in ann_data:
            if 'validate' in ann_data: split = 'validate'

        ann = ann_data.get(split)
        if ann is None:
             raise ValueError(f"Split '{split}' not found in {self.ann_path}. Available keys: {list(ann_data.keys())}")

        self.examples = []
        skipped_count = 0

        for item in ann:
            current_study = item.get('current_study')
            historical_studies = item.get('historical_studies', [])

            if not current_study:
                skipped_count += 1
                continue

            contrastive_target = self.args.get('contrastive_target', 'ffs')

            if contrastive_target == 'finding':
                raw_finding = current_study.get('finding')
                if not isinstance(raw_finding, str) or not raw_finding.strip():
                    skipped_count += 1
                    continue
                finding_text = raw_finding.strip().lower()
                report_ffs = "[CLS]" + finding_text + "[SEP]"
            else:
                ffs_list = current_study.get('findings_factual_serialization', [])
                ffs_list = [str(s).strip().lower() for s in ffs_list if isinstance(s, str) and s.strip()]
                if not ffs_list:
                    skipped_count += 1
                    continue
                report_ffs = "[CLS]" + "[SEP]".join(ffs_list) + "[SEP]"

            indication_text = current_study.get('indication', '')
            indication_text = str(indication_text).strip().lower() if indication_text else ''
            indication = indication_text if indication_text else "[NHI]"

            best_img, best_view = extract_best_view_image(current_study.get('view', {}))
            if not best_img:
                skipped_count += 1
                continue

            current_images = [best_img]
            current_views = [best_view]

            current_dicom_id = os.path.splitext(os.path.basename(best_img))[0]

            max_history_pretrain = self.args.get('max_history', 5)
            historical_images_list = []
            historical_views_list = []
            historical_delta_t_list = []

            if historical_studies:
                _, selected_history = select_history_studies(
                    historical_studies,
                    self.args,
                    current_study.get('study_id'),
                )

                for hist_study in selected_history[:max_history_pretrain]:
                    best_prior_img, best_prior_view = extract_best_view_image(
                        hist_study.get('view', {}),
                        preferred_view=best_view
                    )

                    if best_prior_img:
                        historical_images_list.append([best_prior_img])
                        historical_views_list.append([best_prior_view])
                        historical_delta_t_list.append(
                            _elapsed_days(hist_study.get('delta_t_days'))
                        )

            self.examples.append({
                'current_dicom_id': current_dicom_id,
                'current_study_id': current_study.get('study_id'),
                'subject_id': current_study.get('subject_id'),
                'current_images': current_images,
                'current_view_positions': current_views,
                'report_ffs': report_ffs,
                'indication': indication,
                'historical_images_list': historical_images_list,
                'historical_views_list': historical_views_list,
                'historical_delta_t_list': historical_delta_t_list,
            })

        print(f"[Pretrain Dataset] Loaded {len(self.examples)} samples for split '{split}'. Skipped {skipped_count} samples.")

    def _load_image(self, image_path: str) -> torch.Tensor:
        if not image_path or not isinstance(image_path, str):
            return self.placeholder_img.clone()
        full_path = os.path.join(self.images_dir, image_path)
        try:
            image = Image.open(full_path).convert('RGB')
            if self.processor:
                processed = self.processor(images=image, return_tensors='pt')
                img_tensor = processed['pixel_values'].squeeze(0)
                if img_tensor.shape[-2:] != (self.img_h, self.img_w):
                    img_tensor = torch.nn.functional.interpolate(
                        img_tensor.unsqueeze(0), size=(self.img_h, self.img_w),
                        mode='bilinear', align_corners=False
                    ).squeeze(0)
                return img_tensor
            else:
                return self.placeholder_img.clone()
        except Exception as e:
            print(f"Warning: Could not load image {full_path}: {e}")
            return self.placeholder_img.clone()

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        item = self.examples[idx]

        loaded_curr_imgs = []
        for img_path in item['current_images']:
            loaded_curr_imgs.append(self._load_image(img_path))

        loaded_hist_imgs_list = []
        for hist_imgs in item['historical_images_list']:
            hist_tensors = [self._load_image(p) for p in hist_imgs]
            loaded_hist_imgs_list.append(hist_tensors)

        return {
            **item,
            'loaded_current_images': loaded_curr_imgs,
            'loaded_historical_images_list': loaded_hist_imgs_list
        }


class MIMICCXRPretrainCollator:
    """Collate Stage 1 images and insert placeholders for missing priors."""
    def __init__(self, args: Dict, processor: Any = None):
        self.args = args
        self.is_prior = args.get('is_prior_scan', True)

    def __call__(self, batch: List[Dict[str, Any]]) -> Tuple:
        batch_images = []
        batch_view_positions = []
        batch_patient_ids = []
        batch_study_ids = []
        batch_sample_pids = []
        batch_image_sample_indices = []
        batch_image_history_indices = []
        batch_image_valid_mask = []

        batch_reports_ffs = []
        batch_indications = []
        study_ids_debug = []
        batch_historical_delta_t = []

        for i, sample in enumerate(batch):
            study_ids_debug.append(sample['current_study_id'])
            batch_reports_ffs.append(sample['report_ffs'])
            batch_indications.append(sample.get('indication', "no indication"))
            batch_historical_delta_t.append(sample.get('historical_delta_t_list', []))

            raw_subject_id = sample.get('subject_id')
            if raw_subject_id:
                if isinstance(raw_subject_id, str):
                    clean_id = ''.join(filter(str.isdigit, raw_subject_id))
                    pid = int(clean_id) % 100000000 if clean_id else i
                else:
                    pid = int(raw_subject_id) % 100000000
            else:
                pid = i
            batch_sample_pids.append(pid)

            sid = _stable_numeric_id(sample.get('current_study_id'), fallback=i)

            loaded_curr_tensors = sample['loaded_current_images']
            curr_views = sample['current_view_positions']

            dummy_tensor = torch.zeros_like(loaded_curr_tensors[0]) if loaded_curr_tensors else torch.zeros(3, 224, 224)

            loaded_current_count = 0
            for img_tensor, view_pos in zip(loaded_curr_tensors, curr_views):
                batch_images.append(img_tensor)
                batch_view_positions.append(view_pos)
                batch_patient_ids.append(pid)
                batch_study_ids.append(sid)
                batch_image_sample_indices.append(i)
                batch_image_history_indices.append(0)
                batch_image_valid_mask.append(True)
                loaded_current_count += 1

            if loaded_current_count == 0:
                batch_images.append(dummy_tensor)
                batch_view_positions.append("UNKNOWN_PLACEHOLDER")
                batch_patient_ids.append(-1)
                batch_study_ids.append(-1)
                batch_image_sample_indices.append(i)
                batch_image_history_indices.append(0)
                batch_image_valid_mask.append(False)

            if self.is_prior:
                loaded_prior_count = 0
                loaded_hist_tensors_list = sample['loaded_historical_images_list']
                hist_views_list = sample['historical_views_list']

                for hist_idx, (img_tensors, views) in enumerate(zip(loaded_hist_tensors_list, hist_views_list)):
                    for img_tensor, view_pos in zip(img_tensors, views):
                        batch_images.append(img_tensor)
                        batch_view_positions.append(f"{view_pos}_prior_{hist_idx+1}")
                        batch_patient_ids.append(pid)
                        batch_study_ids.append(-1)
                        batch_image_sample_indices.append(i)
                        batch_image_history_indices.append(hist_idx + 1)
                        batch_image_valid_mask.append(True)
                        loaded_prior_count += 1

                if loaded_prior_count == 0:
                    batch_images.append(dummy_tensor)
                    batch_view_positions.append("MISSING_prior")
                    batch_patient_ids.append(-1)
                    batch_study_ids.append(-1)
                    batch_image_sample_indices.append(i)
                    batch_image_history_indices.append(-1)
                    batch_image_valid_mask.append(False)

        images_tensor = torch.stack(batch_images, dim=0)
        patient_ids_array = np.array(batch_patient_ids)
        batch_sample_pids_array = np.array(batch_sample_pids)
        study_ids_array = np.array(batch_study_ids)

        return (
            study_ids_debug,
            images_tensor,
            batch_reports_ffs,
            patient_ids_array,
            batch_view_positions,
            batch_indications,
            batch_sample_pids_array,
            study_ids_array,
            batch_historical_delta_t,
            torch.tensor(batch_image_sample_indices, dtype=torch.long),
            torch.tensor(batch_image_history_indices, dtype=torch.long),
            torch.tensor(batch_image_valid_mask, dtype=torch.bool),
        )

class MIMICCXRFinetuneDataset(Dataset):
    """Stage 2 dataset for current findings and longitudinal context."""
    def __init__(self, args: Dict, split: str, tokenizer, processor=None, transform=None, max_history: int = None):
        self.args = args
        self.split = split
        self.max_history = int(args.get('max_history', 5) if max_history is None else max_history)
        if self.max_history < 1:
            raise ValueError("max_history must be at least 1")
        self.ann_path = args['ann_path']
        self.images_dir = args['images_dir']

        self.tokenizer = tokenizer
        self.processor = processor

        try:
            if hasattr(processor, 'size') and isinstance(processor.size, dict):
                if 'shortest_edge' in processor.size:
                    self.img_h = self.img_w = processor.size['shortest_edge']
                elif 'height' in processor.size and 'width' in processor.size:
                    self.img_h, self.img_w = processor.size['height'], processor.size['width']
                else:
                    self.img_h, self.img_w = 224, 224
            elif hasattr(processor, 'config') and hasattr(processor.config, 'image_size'):
                self.img_h = self.img_w = processor.config.image_size
            else:
                self.img_h, self.img_w = 224, 224
        except Exception:
            self.img_h, self.img_w = 224, 224

        self.transform = transform
        self.max_seq_length = args.get('max_length', 300)
        self.max_history_len = args.get('max_history_len', 512)
        self.missing_report_prompt = "[NHPR]"

        try:
            with open(self.ann_path, 'r', encoding='utf-8') as f:
                ann_data = json.load(f)
        except Exception as e:
            raise IOError(f"Error reading annotation file: {e}")

        target_split = split
        if split == 'validate' and 'validate' not in ann_data:
            if 'val' in ann_data:
                target_split = 'val'
        elif split == 'val' and 'val' not in ann_data:
            if 'validate' in ann_data:
                target_split = 'validate'

        ann = ann_data.get(target_split)
        if ann is None:
             raise ValueError(f"Split '{split}' not found in annotation file.")

        self.examples = []
        skipped_count = 0
        processed_count = 0

        for item in ann:
            current_study = item.get('current_study')
            raw_historical_studies = item.get('historical_studies', [])

            if not current_study:
                skipped_count += 1
                continue

            best_img, best_view = extract_best_view_image(current_study.get('view', {}))
            if not best_img:
                skipped_count += 1
                continue

            current_images = [best_img]
            current_views = [best_view]

            current_dicom_id = os.path.splitext(os.path.basename(best_img))[0]

            indication_text = current_study.get('indication', '')
            indication_text = str(indication_text).strip().lower() if indication_text is not None else ''
            clean_indication = indication_text if indication_text else "[NHI]"

            pure_indication = "Indication: " + clean_indication

            raw_target_report = current_study.get('finding')
            if not isinstance(raw_target_report, str) or not raw_target_report.strip():
                skipped_count += 1
                continue
            target_report_text = raw_target_report.strip().lower()

            canonical_history, selected_history = select_history_studies(
                raw_historical_studies,
                self.args,
                current_study.get('study_id'),
            )

            processed_historical = []

            for hist_study in selected_history[:self.max_history]:
                best_prior_img, best_prior_view = extract_best_view_image(
                    hist_study.get('view', {}),
                    preferred_view=best_view
                )

                if not best_prior_img:
                    continue

                hist_ffs_list = hist_study.get('findings_factual_serialization', [])
                hist_ffs_list = [str(s).strip().lower() for s in hist_ffs_list if isinstance(s, str) and s.strip()]
                hist_report_text = ". ".join(hist_ffs_list) if hist_ffs_list else self.missing_report_prompt

                delta_t = _elapsed_days(hist_study.get('delta_t_days'))

                processed_historical.append({
                    'study_id': hist_study.get('study_id'),
                    'image_paths': [best_prior_img],
                    'view_positions': [best_prior_view],
                    'report_text': hist_report_text,
                    'delta_t_days': delta_t
                })

            last_prior_ffs = "[NHPR]"
            if self.args.get('use_prior_report', True) and canonical_history:
                anchor_ffs = canonical_history[0].get('findings_factual_serialization', [])
                anchor_ffs = [
                    str(text).strip().lower()
                    for text in anchor_ffs
                    if isinstance(text, str) and text.strip()
                ]
                if anchor_ffs:
                    last_prior_ffs = ". ".join(anchor_ffs)

            if not self.args.get('use_indication', True):
                clean_indication = "[NHI]"
                pure_indication = "Indication: [NHI]"

            self.examples.append({
                'current_dicom_id': current_dicom_id,
                'current_study_id': current_study.get('study_id'),
                'subject_id': current_study.get('subject_id'),
                'current_images': current_images,
                'current_view_positions': current_views,
                'indication': pure_indication,
                'clean_indication': clean_indication,
                'last_prior_ffs': last_prior_ffs,
                'target_report': target_report_text,
                'historical_studies': processed_historical
            })
            processed_count += 1

        print(f"[Finetune Dataset] Loaded {processed_count} samples for split '{split}'. Skipped {skipped_count} samples.")

    def __len__(self) -> int:
        return len(self.examples)

    def _load_image(self, img_path: str, target_size=(224, 224)) -> torch.Tensor:
        full_path = os.path.join(self.images_dir, img_path)
        try:
            image = Image.open(full_path).convert('RGB')
            if self.processor:
                processed = self.processor(images=image, return_tensors='pt')
                img_tensor = processed['pixel_values'].squeeze(0)
                if img_tensor.shape[-2:] != target_size:
                    img_tensor = torch.nn.functional.interpolate(
                        img_tensor.unsqueeze(0), size=target_size, mode='bilinear', align_corners=False
                    ).squeeze(0)
                return img_tensor
            else:
                image = image.resize(target_size, resample=Image.BICUBIC)
                if self.transform:
                    image = self.transform(image)
                if not isinstance(image, torch.Tensor):
                    image = to_tensor(image)
                return image
        except Exception as e:
            print(f"Warning: Could not load image {full_path}: {e}")
            return torch.zeros(3, target_size[0], target_size[1])

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        item = self.examples[idx]
        target_size = (self.img_h, self.img_w)

        curr_imgs_tensors = []
        for img_path in item['current_images']:
            curr_imgs_tensors.append(self._load_image(img_path, target_size))

        if len(curr_imgs_tensors) > 0:
            curr_imgs_stack = torch.stack(curr_imgs_tensors)
        else:
            curr_imgs_stack = torch.zeros(1, 3, target_size[0], target_size[1])

        hist_imgs_list_of_tensors = []
        for hist_item in item['historical_studies']:
            study_views_tensors = []
            for img_path in hist_item['image_paths']:
                study_views_tensors.append(self._load_image(img_path, target_size))

            if len(study_views_tensors) > 0:
                hist_imgs_list_of_tensors.append(torch.stack(study_views_tensors))
            else:
                hist_imgs_list_of_tensors.append(torch.zeros(1, 3, target_size[0], target_size[1]))

        num_hist = len(hist_imgs_list_of_tensors)
        if num_hist < self.max_history:
            pad_len = self.max_history - num_hist
            for _ in range(pad_len):
                hist_imgs_list_of_tensors.append(torch.zeros(1, 3, target_size[0], target_size[1]))

        target_text_raw = item.get('target_report', '')
        if not target_text_raw:
            target_text_raw = "empty report"
        if self.tokenizer.eos_token is None:
            raise ValueError("The report tokenizer must define an EOS token.")
        target_text_token = f"{target_text_raw} {self.tokenizer.eos_token}"

        target_enc = self.tokenizer(
            target_text_token,
            max_length=self.max_seq_length,
            truncation=True,
            return_tensors='pt'
        )
        target_ids = target_enc.input_ids.squeeze(0)

        return {
            "current_images": curr_imgs_stack,
            "history_images": hist_imgs_list_of_tensors,
            "target_ids": target_ids,
            "target_mask": target_enc.attention_mask.squeeze(0),

            "clean_indication": item['clean_indication'],
            "last_prior_ffs": item['last_prior_ffs'],
            "indication": item['indication'],
            "target_report": target_text_raw,
            "current_dicom_id": item['current_dicom_id'],
            "current_study_id": item['current_study_id'],
            "subject_id": item['subject_id'],
            "current_view_positions": item['current_view_positions'],
            "historical_studies": item['historical_studies'],
            "pad_token_id": self.tokenizer.pad_token_id
        }

class MIMICCXRFinetuneCollator:
    """Dynamically pad text and flatten current/prior images for Stage 2."""
    def __init__(self, args: Dict, processor: Any = None, max_history: int = None):
        self.args = args
        self.processor = processor
        self.max_history = int(args.get('max_history', 5) if max_history is None else max_history)

    def __call__(self, batch: List[Dict[str, Any]]) -> Dict:
        batch_current_dicom_ids = []
        batch_current_study_ids = []
        raw_indication_list = []
        batch_target_reports = []

        target_ids_list = []
        target_mask_list = []

        clean_indication_list = []
        last_prior_ffs_list = []
        all_images_list = []
        sample_idx_map = []
        history_idx_map = []
        view_pos_list = []
        is_valid_image_mask = []

        batch_historical_delta_t = []

        for sample_idx_loop, sample in enumerate(batch):
            batch_current_dicom_ids.append(sample.get('current_dicom_id', 'UNKNOWN'))
            batch_current_study_ids.append(sample.get('current_study_id', 0))

            batch_target_reports.append(sample.get('target_report', ''))

            if 'target_ids' in sample:
                target_ids_list.append(sample['target_ids'])
                target_mask_list.append(sample['target_mask'])

            clean_indication_list.append(sample.get('clean_indication', '[NHI]'))
            last_prior_ffs_list.append(sample.get('last_prior_ffs', '[NHPR]'))
            raw_ind = sample.get('indication', "")
            if raw_ind and isinstance(raw_ind, str) and len(raw_ind.strip()) > 0:
                raw_indication_list.append(raw_ind.strip())
            else:
                raw_indication_list.append("[NHI]")

            curr_imgs_tensor = sample['current_images']
            curr_views = sample.get('current_view_positions', ['UNKNOWN'] * len(curr_imgs_tensor))

            for v_idx in range(len(curr_imgs_tensor)):
                img = curr_imgs_tensor[v_idx]
                is_valid = True
                if torch.sum(img) == 0:
                    is_valid = False

                all_images_list.append(img)
                sample_idx_map.append(sample_idx_loop)
                history_idx_map.append(0)
                view_pos_list.append(curr_views[v_idx])
                is_valid_image_mask.append(is_valid)

            sample_hist_delta_t = []

            hist_imgs_list = sample['history_images']
            hist_meta_list = sample.get('historical_studies', [])

            for h_idx in range(self.max_history):
                if h_idx < len(hist_imgs_list):
                    study_imgs_tensor = hist_imgs_list[h_idx]
                else:
                    study_imgs_tensor = torch.zeros(1, *curr_imgs_tensor[0].shape)

                delta_t = -1
                raw_views = []

                if h_idx < len(hist_meta_list) and hist_meta_list[h_idx] is not None:
                    meta = hist_meta_list[h_idx]
                    raw_views = meta.get('view_positions', [])
                    delta_t = meta.get('delta_t_days', -1)

                num_views = study_imgs_tensor.shape[0]
                for v_idx in range(num_views):
                    img = study_imgs_tensor[v_idx]
                    view_pos = raw_views[v_idx] if v_idx < len(raw_views) else "UNKNOWN_HIST"
                    view_pos = f"{view_pos}_prior_{h_idx+1}"

                    cur_is_valid = True
                    if torch.sum(img) == 0:
                        cur_is_valid = False

                    all_images_list.append(img)
                    sample_idx_map.append(sample_idx_loop)
                    history_idx_map.append(h_idx + 1)
                    view_pos_list.append(view_pos)
                    is_valid_image_mask.append(cur_is_valid)

                sample_hist_delta_t.append(delta_t)

            batch_historical_delta_t.append(sample_hist_delta_t)

        if all_images_list:
            all_images_tensor = torch.stack(all_images_list, dim=0)
        else:
            all_images_tensor = torch.zeros(1, 3, 224, 224)

        sample_idx_map_tensor = torch.tensor(sample_idx_map, dtype=torch.long)
        history_idx_map_tensor = torch.tensor(history_idx_map, dtype=torch.long)
        is_valid_image_mask_tensor = torch.tensor(is_valid_image_mask, dtype=torch.bool)

        batch_target_ids = pad_sequence(target_ids_list, batch_first=True, padding_value=-100) if target_ids_list else None
        batch_target_mask = pad_sequence(target_mask_list, batch_first=True, padding_value=0) if target_mask_list else None


        return {
            'batch_current_dicom_ids': batch_current_dicom_ids,
            'batch_current_study_ids': batch_current_study_ids,
            'all_images_tensor': all_images_tensor,
            'sample_idx_map': sample_idx_map_tensor,
            'history_idx_map': history_idx_map_tensor,
            'view_pos_list': view_pos_list,
            'is_valid_image_mask': is_valid_image_mask_tensor,
            'raw_indication_list': raw_indication_list,
            'target_ids': batch_target_ids,
            'target_mask': batch_target_mask,

            'clean_indication_list': clean_indication_list,
            'last_prior_ffs_list': last_prior_ffs_list,
            'batch_historical_delta_t': batch_historical_delta_t,
            'batch_indications': raw_indication_list,
            'batch_target_reports': batch_target_reports
        }
