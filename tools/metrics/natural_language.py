from torchmetrics import Metric
import pandas as pd
import torch
import torch.distributed as dist


class NaturalLanguage(Metric):
    is_differentiable = False
    higher_is_better = True

    def __init__(self, dist_sync_on_step=False):
        super().__init__(dist_sync_on_step=dist_sync_on_step)
        self.add_state('pairs', default=[])

    def update(self, y_hat, y, ids):
        self.pairs.extend(list(zip(y_hat, y, ids)))

    def compute(self):
        if dist.is_available() and dist.is_initialized():
            world_size = dist.get_world_size()
            gathered_pairs = [None for _ in range(world_size)]
            dist.all_gather_object(gathered_pairs, self.pairs)

            all_pairs = []
            for sublist in gathered_pairs:
                if sublist is not None:
                    all_pairs.extend(sublist)
        else:
            all_pairs = self.pairs

        if not all_pairs:
            return {}

        df = pd.DataFrame.from_records(all_pairs, columns=['y_hat', 'y', 'ids']).drop_duplicates()
        return self.scores(df)

    def scores(self, df: pd.DataFrame):
        raise NotImplementedError

    def _apply(self, fn):
        from torch import Tensor
        this = super(Metric, self)._apply(fn)
        is_cpu_move = False
        try:
            test_tensor = torch.tensor(1, device=self.device)
            if fn(test_tensor).device.type == 'cpu':
                is_cpu_move = True
        except Exception:
            pass

        if is_cpu_move:
            if hasattr(this, 'pairs'):
                this.pairs.clear()

        for key, value in this._defaults.items():
            if isinstance(value, Tensor):
                this._defaults[key] = fn(value)
            if hasattr(this, key):
                current_val = getattr(this, key)
                if isinstance(current_val, Tensor):
                    setattr(this, key, fn(current_val))
        return this