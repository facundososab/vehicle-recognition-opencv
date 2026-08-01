import argparse
import json
from pathlib import Path

import torch

from config import IMG_SIZE, MODEL_DIR
from model import build_model


def main():
    parser = argparse.ArgumentParser(
        description="Exporta un checkpoint .pt a formato ONNX.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=MODEL_DIR / "vehicle_classifier_best.pt",
        help="Ruta al checkpoint .pt a exportar.",
    )
    args = parser.parse_args()

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    class_names = checkpoint["class_names"]

    model = build_model(len(class_names), pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    dummy = torch.randn(1, 3, IMG_SIZE, IMG_SIZE)
    output_path = MODEL_DIR / "vehicle_classifier.onnx"

    torch.onnx.export(
        model,
        dummy,
        output_path,
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={
            "input": {0: "batch"},
            "logits": {0: "batch"},
        },
        opset_version=17,
        dynamo=False,
    )

    with open(MODEL_DIR / "classes.json", "w", encoding="utf-8") as file:
        json.dump(class_names, file, ensure_ascii=False, indent=2)

    print(f"Checkpoint: {args.checkpoint}")
    print(f"ONNX exportado a: {output_path}")
    print(f"Clases exportadas: {class_names}")


if __name__ == "__main__":
    main()

