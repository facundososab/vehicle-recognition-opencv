import json

import torch

from config import IMG_SIZE, MODEL_DIR
from model import build_model


def main():
    checkpoint_path = MODEL_DIR / "vehicle_classifier_best.pt"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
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

    with open(MODEL_DIR / "classes.json", "w", encoding="utf-8") as f:
        json.dump(class_names, f, ensure_ascii=False, indent=2)

    print(f"ONNX exportado a: {output_path}")
    print(f"Clases exportadas a: {MODEL_DIR / 'classes.json'}")


if __name__ == "__main__":
    main()
