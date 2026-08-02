import torch.nn as nn
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

from config import DROPOUT


def build_model(num_classes: int, pretrained: bool = True):
    weights = EfficientNet_B0_Weights.DEFAULT if pretrained else None
    model = efficientnet_b0(weights=weights)

    # Cabeza de clasificación más profunda que la original (Dropout→Linear).
    # La capa intermedia de 256 neuronas con GELU crea un espacio de
    # representación especializado para separar las clases confusas
    # (van/suv/car) antes de la decisión final.
    # GELU es más suave que ReLU y funciona mejor con backbones ImageNet.
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=DROPOUT, inplace=False),
        nn.Linear(in_features, 256),
        nn.GELU(),
        nn.Dropout(p=0.20),
        nn.Linear(256, num_classes),
    )
    return model
