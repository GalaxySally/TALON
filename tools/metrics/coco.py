"""Distributed COCO-style report-generation metrics."""

from pycocoevalcap.bleu.bleu import Bleu
from pycocoevalcap.cider.cider import Cider
from pycocoevalcap.meteor.meteor import Meteor
from pycocoevalcap.rouge.rouge import Rouge
from torchmetrics import Metric
import csv
import os
import pandas as pd
import re
import torch

class COCOCaptionMetrics(Metric):
    is_differentiable = False
    full_state_update = False

    def __init__(
            self,
            metrics=None,
            save=False,
            save_individual_scores=False,
            save_bootstrapped_scores=False,
            exp_dir=None,
            dist_sync_on_step=False,
    ):
        super().__init__(dist_sync_on_step=dist_sync_on_step)

        if metrics is None:
            metrics = ["bleu", "cider", "meteor", "rouge"]
        self.add_state("predictions", default=[])
        self.add_state("labels", default=[])
        self.add_state("ids", default=[])

        self.metrics = [metric.lower() for metric in metrics]
        unsupported = set(self.metrics) - {"bleu", "cider", "meteor", "rouge"}
        if unsupported:
            raise ValueError(f"Unsupported COCO metrics: {sorted(unsupported)}")
        self.save = save
        self.save_individual_scores = save_individual_scores
        self.save_bootstrapped_scores = save_bootstrapped_scores
        self.exp_dir = exp_dir

        self.num_metrics = 0
        if "bleu" in self.metrics:
            self.bleu = Bleu(4)
            self.num_metrics += 4
        if "meteor" in self.metrics:
            self.meteor = Meteor()
            self.num_metrics += 1
        if "rouge" in self.metrics:
            self.rouge = Rouge()
            self.num_metrics += 1
        if "cider" in self.metrics:
            self.cider = Cider()
            self.num_metrics += 1


    def update(self, predictions, labels, ids):
        """Store one generated report and one reference report per identifier."""
        if not (len(predictions) == len(labels) == len(ids)):
            raise ValueError("predictions, labels, and ids must have equal lengths")
        self.predictions.extend(list(predictions))
        self.labels.extend(list(labels))
        self.ids.extend(list(ids))

    def compute(self):
        if torch.distributed.is_initialized():
            predictions_gathered = [None] * torch.distributed.get_world_size()
            labels_gathered = [None] * torch.distributed.get_world_size()
            ids_gathered = [None] * torch.distributed.get_world_size()
            torch.distributed.all_gather_object(predictions_gathered, self.predictions)
            torch.distributed.all_gather_object(labels_gathered, self.labels)
            torch.distributed.all_gather_object(ids_gathered, self.ids)
            self.predictions = [j for i in predictions_gathered for j in i]
            self.labels = [j for i in labels_gathered for j in i]
            self.ids = [j for i in ids_gathered for j in i]

        return self.score()

    def score(self):
        is_global_zero = (not torch.distributed.is_initialized()) or (torch.distributed.get_rank() == 0)

        if torch.cuda.is_available() and torch.distributed.is_initialized():
            current_device = torch.device(f'cuda:{torch.cuda.current_device()}')
        else:
            current_device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

        score_keys = []
        if "bleu" in self.metrics:
            score_keys.extend(["chen_bleu_1", "chen_bleu_2", "chen_bleu_3", "chen_bleu_4"])
        if "meteor" in self.metrics:
            score_keys.append("chen_meteor")
        if "rouge" in self.metrics:
            score_keys.append("chen_rouge")
        if "cider" in self.metrics:
            score_keys.append("chen_cider")

        score_tensors = {k: torch.tensor(0.0, device=current_device, dtype=torch.float32) for k in score_keys}

        example_scores = {}

        if is_global_zero:
            predictions, labels = {}, {}
            for i, j, k in zip(self.ids, self.predictions, self.labels):
                def _norm_punct(text):
                    return re.sub(r'\s+([,.;:!?])', r'\1', text)

                j_norm = _norm_punct(str(j).lower())
                k_norm = _norm_punct(str(k).lower())
                predictions[i] = [re.sub(' +', ' ', j_norm.replace(".", " ."))]
                labels[i] = [re.sub(' +', ' ', k_norm.replace(".", " ."))]

            if "bleu" in self.metrics:
                score, scores = self.bleu.compute_score(labels, predictions)
                score_tensors["chen_bleu_1"].fill_(float(score[0]))
                score_tensors["chen_bleu_2"].fill_(float(score[1]))
                score_tensors["chen_bleu_3"].fill_(float(score[2]))
                score_tensors["chen_bleu_4"].fill_(float(score[3]))
                example_scores["chen_bleu_1"] = scores[0]
                example_scores["chen_bleu_2"] = scores[1]
                example_scores["chen_bleu_3"] = scores[2]
                example_scores["chen_bleu_4"] = scores[3]
            if "meteor" in self.metrics:
                score, scores = self.meteor.compute_score(labels, predictions)
                score_tensors["chen_meteor"].fill_(float(score))
                example_scores["chen_meteor"] = scores
            if "rouge" in self.metrics:
                score, scores = self.rouge.compute_score(labels, predictions)
                score_tensors["chen_rouge"].fill_(float(score))
                example_scores["chen_rouge"] = scores
            if "cider" in self.metrics:
                score, scores = self.cider.compute_score(labels, predictions)
                score_tensors["chen_cider"].fill_(float(score))
                example_scores["chen_cider"] = scores

        if torch.distributed.is_initialized():
            torch.distributed.barrier()

        if torch.distributed.is_initialized():
            for k in score_tensors:
                torch.distributed.broadcast(score_tensors[k], src=0)

        accumulated_scores = {k: v.item() for k, v in score_tensors.items()}

        if is_global_zero:
            if self.save:
                with open(
                    os.path.join(self.exp_dir, "predictions.csv"),
                    "w",
                    encoding="utf-8",
                    newline="",
                ) as f:
                    writer = csv.writer(f)
                    writer.writerow(["prediction", "label", "id"])
                    for row in zip(self.predictions, self.labels, self.ids):
                        writer.writerow([row[0], row[1][0] if isinstance(row[1], list) else row[1], row[2]])

            if self.save_individual_scores:
                df = pd.DataFrame(example_scores)
                df.to_csv(os.path.join(self.exp_dir, "individual_scores.csv"))

            if self.save_bootstrapped_scores:
                df = pd.DataFrame(accumulated_scores, index=[0, ])
                save_path = os.path.join(self.exp_dir, "bootstrapped_scores.csv")
                header = False if os.path.isfile(save_path) else True
                df.to_csv(save_path, mode="a", header=header, index=False)

        if torch.distributed.is_initialized():
            torch.distributed.barrier()

        return accumulated_scores
