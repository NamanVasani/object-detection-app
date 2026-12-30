"""Make the small model files the photo check uses. Run once on a computer with ultralytics, CLIP and onnx installed:

    python -m photo.export
"""
from pathlib import Path
import shutil

import clip
import numpy as np
from onnxruntime.quantization import QuantType, quantize_dynamic
import torch
from ultralytics import YOLO

from . import names

HERE = Path(__file__).resolve().parent
OUT = HERE / "models"


def save(model, name, size):
    shutil.move(model.export(format="onnx", imgsz=size, simplify=True, opset=17), OUT / name)


def main():
    OUT.mkdir(exist_ok=True)
    save(YOLO("yolo11s.pt"), "objects.onnx", 640)
    save(YOLO(HERE.parent / "best.pt"), "helmet.onnx", 800)
    words = YOLO("yolov8s-worldv2.pt")
    words.set_classes(names.WORDS)  # the words are baked in, so the server never needs the 340 MB text model
    save(words, "extras.onnx", 640)

    model, _ = clip.load("ViT-B/32", device="cpu")
    with torch.no_grad():
        text = model.encode_text(clip.tokenize(names.LOOK_TEXT))
        np.save(OUT / "look-text.npy", (text / text.norm(dim=-1, keepdim=True)).numpy().astype(np.float32))
        full = OUT / "look-full.onnx"
        torch.onnx.export(model.visual.float(), torch.zeros(1, 3, 224, 224), str(full), input_names=["image"],
                          output_names=["seen"], opset_version=17, dynamo=False)
    # reduce_range: some Intel servers overflow with 8 full bits and give other answers than the Mac
    quantize_dynamic(str(full), str(OUT / "look.onnx"), weight_type=QuantType.QUInt8,
                     op_types_to_quantize=["MatMul", "Gemm"], reduce_range=True)


if __name__ == "__main__":
    main()
