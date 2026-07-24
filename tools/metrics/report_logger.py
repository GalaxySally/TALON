"""Per-study report and temporal-weight logging."""

import torch
from torchmetrics import Metric
import pandas as pd
import os
from typing import List, Optional, Any
import torch.distributed as dist

class ReportLogger(Metric):
    full_state_update = False

    def __init__(self, save_dir, split='val', dist_sync_on_step=False):
        super().__init__(dist_sync_on_step=dist_sync_on_step)
        self.save_dir = save_dir
        self.split = split
        self.reports = []

    def update(self,
               generated_reports: List[str],
               dicom_ids: List[str],
               labels: List[str],
               alpha_trend: Optional[Any] = None,
               gate_value: Optional[Any] = None,
               alpha_sim: Optional[Any] = None,
               alpha_chg: Optional[Any] = None
               ):
        """Store generated reports and their diagnostic temporal weights."""
        if isinstance(generated_reports, str):
            generated_reports = [generated_reports]
        if isinstance(dicom_ids, str):
            dicom_ids = [dicom_ids]
        if isinstance(labels, str):
            labels = [labels]

        batch_size = len(generated_reports)
        if len(dicom_ids) != batch_size or len(labels) != batch_size:
            raise ValueError(
                "generated_reports, dicom_ids, and labels must have equal lengths"
            )

        def process_extra_data(data):
            if data is None:
                return [None] * batch_size

            if isinstance(data, torch.Tensor):
                data = data.detach().cpu().numpy().tolist()

            if not isinstance(data, list):
                data = [data] * batch_size

            if len(data) < batch_size:
                data.extend([None] * (batch_size - len(data)))

            processed = []
            for d in data:
                if isinstance(d, list):
                    rounded_list = [round(float(v), 4) if isinstance(v, (float, int)) else v for v in d]
                    processed.append(str(rounded_list))
                elif isinstance(d, float):
                    processed.append(round(d, 4))
                elif isinstance(d, int):
                    processed.append(d)
                else:
                    processed.append(str(d))
            return processed

        trend_list = process_extra_data(alpha_trend)
        gate_list = process_extra_data(gate_value)
        sim_list = process_extra_data(alpha_sim)
        chg_list = process_extra_data(alpha_chg)

        batch_data = []
        for i in range(batch_size):
            entry = {
                "dicom_id": str(dicom_ids[i]),
                "generated_report": str(generated_reports[i]),
                "label": str(labels[i]),
                "alpha_trend": trend_list[i],
                "gate_value": gate_list[i],
                "alpha_sim": sim_list[i],
                "alpha_chg": chg_list[i]
            }
            batch_data.append(entry)

        self.reports.extend(batch_data)

    def compute(self, epoch):
        return self.log(epoch)

    def log(self, epoch):
        if dist.is_available() and dist.is_initialized():
            gathered_reports = [None for _ in range(dist.get_world_size())]
            dist.all_gather_object(gathered_reports, self.reports)

            if dist.get_rank() == 0:
                all_reports = []
                for sublist in gathered_reports:
                    all_reports.extend(sublist)
            else:
                return {}
        else:
            all_reports = self.reports

        if not all_reports:
            return {}

        save_path = os.path.join(self.save_dir, self.split)
        os.makedirs(save_path, exist_ok=True)

        try:
            df = pd.DataFrame(all_reports)
            df['dicom_id'] = df['dicom_id'].astype(str)
            df = df.drop_duplicates(subset='dicom_id', keep='last')

            file_name = os.path.join(save_path, f'reports_epoch_{epoch}.csv')
            df.to_csv(file_name, index=False)
            print(f"[{self.split}] Saved detailed reports to {file_name}")
        except Exception as e:
            print(f"[{self.split}] Error saving reports: {e}")

        return {}

    def reset(self):
        self.reports = []
        super().reset()
