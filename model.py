import torch.nn as nn
from torchvision.models import EfficientNet_B2_Weights, efficientnet_b2

from config import DROPOUT


def build_model(num_classes: int, pretrained: bool = True):
    weights = EfficientNet_B2_Weights.DEFAULT if pretrained else None
    model = efficientnet_b2(weights=weights)

    # EfficientNet-B2 vs B0:
    #   - Resolución nativa: 260px vs 224px → más detalle por vehículo
    #   - Parámetros: 7.7M vs 5.3M → más capacidad para features sutiles
    #   - Profundidad de features: 1408 vs 1280 en la penúltima capa
    #
    # Cabeza más profunda: la capa intermedia de 512 neuronas crea un espacio
    # de representación especializado para separar car/SUV/pickup antes de la
    # decisión final (la diferencia entre estas clases es de pocos píxeles de
    # proporción — necesita más capacidad que un Linear directo).
    in_features = model.classifier[1].in_features  # 1408 para B2
    model.classifier = nn.Sequential(
        nn.Dropout(p=DROPOUT, inplace=False),
        nn.Linear(in_features, 512),
        nn.GELU(),
        nn.Dropout(p=0.20),
        nn.Linear(512, num_classes),
    )
    return model
