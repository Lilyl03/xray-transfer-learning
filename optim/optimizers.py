import torch


def build_optimizer(model, method, lr_head, lr_backbone, weight_decay):
    """torch.optim.Adam over TRAINABLE parameters only.
      scratch, frozen : one group at lr_head
      finetune        : backbone at lr_backbone, model.fc at lr_head
    """
    if method in ("scratch", "frozen"):
        params = [p for p in model.parameters() if p.requires_grad]
        return torch.optim.Adam(params, lr=lr_head, weight_decay=weight_decay)

    if method == "finetune":
        head_ids = {id(p) for p in model.fc.parameters()}
        backbone_params = [p for p in model.parameters() if p.requires_grad and id(p) not in head_ids]
        head_params = [p for p in model.fc.parameters() if p.requires_grad]

        param_groups = []
        if head_params:
            param_groups.append({"params": head_params, "lr": lr_head})
        if backbone_params:
            param_groups.append({"params": backbone_params, "lr": lr_backbone})
        return torch.optim.Adam(param_groups, weight_decay=weight_decay)

    raise ValueError(f"Unknown method: {method}")