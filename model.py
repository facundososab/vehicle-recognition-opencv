import torch.nn as nn
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

from config import DROPOUT


def build_model(num_classes: int, pretrained: bool = True):
    weights = EfficientNet_B0_Weights.DEFAULT if pretrained else None
    model = efficientnet_b0(weights=weights)

    in_features = model.classifier[1].in_features
    model.classifier[0] = nn.Dropout(p=DROPOUT, inplace=True)
    model.classifier[1] = nn.Linear(in_features, num_classes)
    return model


def freeze_feature_extractor(model) -> None:
    for parameter in model.features.parameters():
        parameter.requires_grad = False
    for parameter in model.classifier.parameters():
        parameter.requires_grad = True


def unfreeze_last_feature_blocks(model, count: int) -> None:
    # Partimos de un extractor completamente congelado y abrimos únicamente
    # los últimos bloques. Para un dataset pequeño esto reduce sobreajuste.
    freeze_feature_extractor(model)
    blocks = list(model.features.children())
    for block in blocks[-max(0, count):]:
        for parameter in block.parameters():
            parameter.requires_grad = True


def trainable_parameters(model):
    return [parameter for parameter in model.parameters() if parameter.requires_grad]
