"""Released O-LoRA projection settings for the shared Ouro core."""

import torch
from torch.nn import functional as F

from looplora.adapters import ProjectionAdapter


class OLoRAAdapter(ProjectionAdapter):
    def start_task(self, rank):
        super().start_task(rank, train_old=False, learn_amplitude=False)
        with torch.no_grad():
            self.branches[-1].c.fill_(32 / rank)

    def finish_task(self):
        super().finish_task(normalize=False)

    def _apply_branches(self, x, psi, branches):
        inputs = F.dropout(x, p=0.1, training=self.training)
        return super()._apply_branches(inputs, psi, branches)
