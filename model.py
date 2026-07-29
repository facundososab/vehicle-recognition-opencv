import torch.nn as nn
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

from config import DROPOUT


def build_model(num_classes: int, pretrained: bool = True):
    weights = EfficientNet_B0_Weights.DEFAULT if pretrained else None
    model = efficientnet_b0(weights=weights)

    # EfficientNet-B0 ya trae Dropout + Linear. Conservamos esa estructura,
    # aumentando un poco el dropout para combatir el sobreajuste observado.
    in_features = model.classifier[1].in_features
    model.classifier[0] = nn.Dropout(p=DROPOUT, inplace=True)
    model.classifier[1] = nn.Linear(in_features, num_classes)
    return model
