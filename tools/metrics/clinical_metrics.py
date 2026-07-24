"""Distributed clinical-efficacy and RadGraph metrics."""

import re

import torch

from tools.metrics.natural_language import NaturalLanguage
from tools.metrics.radgraph import F1RadGraph
from tools.metrics.f1chexbert import F1CheXbert


def _deduplicate_text_pairs_by_id(table):
    """Remove DistributedSampler padding duplicates while preserving order."""
    if len(table.get('ids', [])) != len(table.get('hyps', [])):
        return table

    seen = set()
    unique_hyps, unique_refs, unique_ids = [], [], []
    for hypothesis, reference, sample_id in zip(
        table['hyps'], table['refs'], table['ids']
    ):
        key = str(sample_id)
        if key in seen:
            continue
        seen.add(key)
        unique_hyps.append(hypothesis)
        unique_refs.append(reference)
        unique_ids.append(sample_id)

    table['hyps'] = unique_hyps
    table['refs'] = unique_refs
    table['ids'] = unique_ids
    return table


class RadGraphMetrics(NaturalLanguage):
    is_differentiable = False
    full_state_update = False

    def __init__(
            self,
            radgraph_path,
            mbatch_size=16,
            save_class_scores=False,
            save_outputs=False,
            exp_dir=None,
    ):
        super().__init__(dist_sync_on_step=False)
        self.radgraph_path = radgraph_path
        self.mbatch_size = mbatch_size

        # A plain list avoids registering the large scorer as metric state.
        self.f1radgraph_partial_list = [None]
        self._radgraph_initialized = False

    def mini_batch(self, iterable, mbatch_size=1):
        length = len(iterable)
        for i in range(0, length, mbatch_size):
            yield iterable[i:min(i + mbatch_size, length)]

    def compute(self):
        table = {'hyps': [], 'refs': [], 'ids': []}

        if hasattr(self, 'pairs') and len(self.pairs) > 0:
            for i in self.mini_batch(self.pairs, self.mbatch_size):
                y_hat, y, ids = zip(*i)
                def _norm_punct(text):
                    return re.sub(r'\s+([,.;:!?])', r'\1', text)

                table['hyps'].extend([_norm_punct(str(h).lower().strip()) for h in y_hat])
                table['refs'].extend([_norm_punct(str(r).lower().strip()) for r in y])
                table['ids'].extend(ids)
        elif hasattr(self, 'hypotheses') and hasattr(self, 'references'):
            table['hyps'].extend(self.hypotheses)
            table['refs'].extend(self.references)

        # Gather once, then compute the expensive metric only on rank zero.
        if torch.distributed.is_initialized():
            y_hat_gathered = [None] * torch.distributed.get_world_size()
            y_gathered = [None] * torch.distributed.get_world_size()
            ids_gathered = [None] * torch.distributed.get_world_size()

            torch.distributed.all_gather_object(y_hat_gathered, table['hyps'])
            torch.distributed.all_gather_object(y_gathered, table['refs'])
            torch.distributed.all_gather_object(ids_gathered, table['ids'])

            table['hyps'] = [j for i in y_hat_gathered for j in i]
            table['refs'] = [j for i in y_gathered for j in i]
            table['ids'] = [j for i in ids_gathered for j in i]

        table = _deduplicate_text_pairs_by_id(table)

        is_global_zero = (not torch.distributed.is_initialized()) or (torch.distributed.get_rank() == 0)

        if torch.cuda.is_available() and torch.distributed.is_initialized():
            current_device = torch.device(f'cuda:{torch.cuda.current_device()}')
        else:
            current_device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

        score_tensor = torch.tensor(0.0, device=current_device, dtype=torch.float32)

        if is_global_zero:
            if not self._radgraph_initialized:
                gpu_id = current_device.index if current_device.type == 'cuda' else -1

                self.f1radgraph_partial_list[0] = F1RadGraph(
                    reward_level='partial',
                    model_path=self.radgraph_path,
                    cuda=gpu_id
                )
                self._radgraph_initialized = True

            f1radgraph_partial = self.f1radgraph_partial_list[0]

            if len(table['hyps']) > 0:
                partial_mean_reward, _, _, _ = f1radgraph_partial(
                    hyps=table['hyps'],
                    refs=table['refs']
                )

                if isinstance(partial_mean_reward, tuple):
                    score_val = partial_mean_reward[1]
                else:
                    score_val = partial_mean_reward

                score_tensor.fill_(float(score_val))

        if torch.distributed.is_initialized():
            torch.distributed.barrier()

        if torch.distributed.is_initialized():
            torch.distributed.broadcast(score_tensor, src=0)

        scores = {
            "F1-Radgraph-partial": score_tensor.item(),
        }

        return scores


class F1CheXbertMetrics(NaturalLanguage):
    is_differentiable = False
    full_state_update = False

    def __init__(
            self,
            chexbert_path,
            model_path,
            mbatch_size=16,
            save_class_scores=False,
            save_outputs=False,
            exp_dir=None,
    ):
        super().__init__(dist_sync_on_step=False)
        self.chexbert_path = chexbert_path
        self.model_path = model_path
        self.mbatch_size = mbatch_size

        # A plain list avoids registering the large scorer as metric state.
        self.f1chexbert_list = [None]
        self._chexbert_initialized = False

    def mini_batch(self, iterable, mbatch_size=1):
        length = len(iterable)
        for i in range(0, length, mbatch_size):
            yield iterable[i:min(i + mbatch_size, length)]


    def compute(self):
        table = {'hyps': [], 'refs': [], 'ids': []}

        if hasattr(self, 'pairs') and len(self.pairs) > 0:
            for i in self.mini_batch(self.pairs, self.mbatch_size):
                y_hat, y, ids = zip(*i)
                def _norm_punct(text):
                    return re.sub(r'\s+([,.;:!?])', r'\1', text)

                table['hyps'].extend([_norm_punct(str(h).lower().strip()) for h in y_hat])
                table['refs'].extend([_norm_punct(str(r).lower().strip()) for r in y])
                table['ids'].extend(ids)
        elif hasattr(self, 'hypotheses') and hasattr(self, 'references'):
            table['hyps'].extend(self.hypotheses)
            table['refs'].extend(self.references)

        # Gather once, then compute the expensive metric only on rank zero.
        if torch.distributed.is_initialized():
            y_hat_gathered = [None] * torch.distributed.get_world_size()
            y_gathered = [None] * torch.distributed.get_world_size()
            ids_gathered = [None] * torch.distributed.get_world_size()

            torch.distributed.all_gather_object(y_hat_gathered, table['hyps'])
            torch.distributed.all_gather_object(y_gathered, table['refs'])
            torch.distributed.all_gather_object(ids_gathered, table['ids'])

            table['hyps'] = [j for i in y_hat_gathered for j in i]
            table['refs'] = [j for i in y_gathered for j in i]
            table['ids'] = [j for i in ids_gathered for j in i]

        table = _deduplicate_text_pairs_by_id(table)

        is_global_zero = (not torch.distributed.is_initialized()) or (torch.distributed.get_rank() == 0)

        if torch.cuda.is_available() and torch.distributed.is_initialized():
            current_device = torch.device(f'cuda:{torch.cuda.current_device()}')
        else:
            current_device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

        score_keys = [
            "chexbert_5_micro_f1", "chexbert_5_macro_f1",
            "chexbert_all_micro_p", "chexbert_all_micro_r", "chexbert_all_micro_f1",
            "chexbert_all_macro_p", "chexbert_all_macro_r", "chexbert_all_macro_f1",
            "chexbert_accuracy"
        ]

        score_tensors = {k: torch.tensor(0.0, device=current_device, dtype=torch.float32) for k in score_keys}

        if is_global_zero:
            if not self._chexbert_initialized:
                f1_module = F1CheXbert(
                    chexbert_checkpoint=self.chexbert_path,
                    model_checkpoint=self.model_path,
                    tokenizer_checkpoint=self.model_path,
                    cuda=True
                )
                self.f1chexbert_list[0] = f1_module.to(current_device)
                self._chexbert_initialized = True

            f1chexbert = self.f1chexbert_list[0]

            if len(table['hyps']) > 0:
                accuracy, accuracy_per_sample, chexbert_all, chexbert_5 = f1chexbert(hyps=table['hyps'], refs=table['refs'])

                chexbert_5_micro_f1 = chexbert_5["micro avg"]
                chexbert_all_micro_f1 = chexbert_all["micro avg"]
                chexbert_5_macro_f1 = chexbert_5["macro avg"]
                chexbert_all_macro_f1 = chexbert_all["macro avg"]

                score_tensors["chexbert_5_micro_f1"].fill_(float(chexbert_5_micro_f1["f1-score"]))
                score_tensors["chexbert_5_macro_f1"].fill_(float(chexbert_5_macro_f1["f1-score"]))
                score_tensors["chexbert_all_micro_p"].fill_(float(chexbert_all_micro_f1['precision']))
                score_tensors["chexbert_all_micro_r"].fill_(float(chexbert_all_micro_f1['recall']))
                score_tensors["chexbert_all_micro_f1"].fill_(float(chexbert_all_micro_f1["f1-score"]))
                score_tensors["chexbert_all_macro_p"].fill_(float(chexbert_all_macro_f1['precision']))
                score_tensors["chexbert_all_macro_r"].fill_(float(chexbert_all_macro_f1['recall']))
                score_tensors["chexbert_all_macro_f1"].fill_(float(chexbert_all_macro_f1["f1-score"]))
                score_tensors["chexbert_accuracy"].fill_(float(accuracy))

        if torch.distributed.is_initialized():
            torch.distributed.barrier()

        if torch.distributed.is_initialized():
            for k in score_keys:
                torch.distributed.broadcast(score_tensors[k], src=0)

        scores = {k: score_tensors[k].item() for k in score_keys}
        return scores
