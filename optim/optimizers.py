"""TODO: write this yourself."""
import torch


def build_optimizer(model, method, lr_head, lr_backbone, weight_decay):
    """torch.optim.Adam over TRAINABLE parameters only.
      scratch, frozen : one group at lr_head
      finetune        : backbone at lr_backbone, model.fc at lr_head
    """
    raise NotImplementedError("TODO: build_optimizer")
