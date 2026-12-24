"""ResNet-18 and the transfer-learning operations. TODOs: write these yourself."""
import torch.nn as nn
import torchvision


def build_model(method):
    weights = None if method == "scratch" else torchvision.models.ResNet18_Weights.IMAGENET1K_V1
    model = torchvision.models.resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, 2)
    return model


def freeze_backbone(model):
    """requires_grad = False for everything except model.fc."""
    raise NotImplementedError("TODO: freeze_backbone")


def set_bn_eval(model):
    """Put every BatchNorm module in eval mode and nothing else."""
    raise NotImplementedError("TODO: set_bn_eval")
