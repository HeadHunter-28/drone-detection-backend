import os
import time
import numpy as np
import cv2
import torch

from utils.visualization import CLASS_NAMES, NUM_CLASSES

CONF_THRESH = 0.30
IMG_SIZE    = 640

if torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
    DEVICE_NAME = "Apple MPS"
elif torch.cuda.is_available():
    DEVICE = torch.device("cuda")
    DEVICE_NAME = f"CUDA: {torch.cuda.get_device_name(0)}"
else:
    DEVICE = torch.device("cpu")
    DEVICE_NAME = "CPU"

UL_DEVICE = "mps" if DEVICE.type == "mps" else (0 if DEVICE.type == "cuda" else "cpu")

def build_fasterrcnn(weights_path=None):
    from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_320_fpn
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
    model = fasterrcnn_mobilenet_v3_large_320_fpn(weights=None)
    in_f  = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_f, NUM_CLASSES + 1)
    if weights_path and os.path.exists(weights_path):
        state = torch.load(weights_path, map_location="cpu")
        model.load_state_dict(state)
    return model.to(DEVICE).eval()

def build_ssd(weights_path=None):
    from torchvision.models.detection import ssdlite320_mobilenet_v3_large
    from torchvision.models.detection.ssd import SSDClassificationHead
    model = ssdlite320_mobilenet_v3_large(weights="DEFAULT")
    in_ch = [672, 480, 512, 256, 256, 128]
    n_anc = model.anchor_generator.num_anchors_per_location()
    model.head.classification_head = SSDClassificationHead(in_ch, n_anc, NUM_CLASSES + 1)
    if weights_path and os.path.exists(weights_path):
        state = torch.load(weights_path, map_location="cpu")
        model.load_state_dict(state)
    return model.to(DEVICE).eval()

_models = {}

def get_models(yolo_path, detr_path, frcnn_path, ssd_path):
    global _models
    if _models:
        return _models
    print("Loading all models...")
    try:
        from ultralytics import YOLO, RTDETR
        if os.path.exists(yolo_path):
            _models["YOLOv8s"] = YOLO(yolo_path)
            print("  ✅ YOLOv8s loaded")
        if os.path.exists(detr_path):
            _models["RT-DETR-L"] = RTDETR(detr_path)
            print("  ✅ RT-DETR-L loaded")
    except Exception as e:
        print(f"  ⚠️  Ultralytics models failed: {e}")

    try:
        if os.path.exists(frcnn_path):
            _models["Faster-RCNN"] = build_fasterrcnn(frcnn_path)
            print("  ✅ Faster-RCNN loaded")
    except Exception as e:
        print(f"  ⚠️  Faster-RCNN failed: {e}")

    try:
        if os.path.exists(ssd_path):
            _models["SSD"] = build_ssd(ssd_path)
            print("  ✅ SSD loaded")
    except Exception as e:
        print(f"  ⚠️  SSD failed: {e}")

    print(f"  🎯 {len(_models)}/4 models loaded on {DEVICE_NAME}")
    return _models

def infer_ultralytics(model, img_np: np.ndarray, conf: float = CONF_THRESH):
    t0 = time.perf_counter()
    res = model.predict(img_np, imgsz=IMG_SIZE, conf=conf, device=UL_DEVICE, verbose=False)
    ms = (time.perf_counter() - t0) * 1000.0
    r = res[0]
    if r.boxes and len(r.boxes):
        return (
            r.boxes.xyxy.cpu().numpy(),
            r.boxes.conf.cpu().numpy(),
            r.boxes.cls.cpu().numpy().astype(int),
            ms,
        )
    return np.zeros((0, 4)), np.zeros(0), np.zeros(0, int), ms

def infer_torchvision(model, img_np: np.ndarray, conf: float = CONF_THRESH, sz=None):
    h, w = img_np.shape[:2]
    inp = img_np if sz is None else cv2.resize(img_np, (sz, sz))
    ih, iw = inp.shape[:2]
    inp_rgb = cv2.cvtColor(inp, cv2.COLOR_BGR2RGB)
    t = torch.from_numpy(inp_rgb.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(DEVICE)
    t0 = time.perf_counter()
    with torch.no_grad():
        pred = model(t)[0]
    ms = (time.perf_counter() - t0) * 1000.0
    mask = pred["scores"].cpu().numpy() >= conf
    boxes  = pred["boxes"].cpu().numpy()[mask]
    scores = pred["scores"].cpu().numpy()[mask]
    labels = (pred["labels"].cpu().numpy()[mask] - 1).clip(min=0)
    if sz and len(boxes):
        boxes[:, 0] *= w / iw; boxes[:, 2] *= w / iw
        boxes[:, 1] *= h / ih; boxes[:, 3] *= h / ih
    return boxes, scores, labels, ms

def boxes_to_list(boxes, scores, labels):
    results = []
    for box, score, lbl in zip(boxes, scores, labels):
        cls = int(lbl)
        name = CLASS_NAMES[cls] if 0 <= cls < NUM_CLASSES else "Unknown"
        results.append({
            "x1": float(box[0]), "y1": float(box[1]),
            "x2": float(box[2]), "y2": float(box[3]),
            "score": float(score),
            "class_id": cls,
            "class_name": name,
        })
    return results

def detect_with_model(model_name: str, model_obj, img_np: np.ndarray, conf: float):
    preprocess_start = time.perf_counter()
    if model_name in ("YOLOv8s", "RT-DETR-L"):
        boxes, scores, labels, infer_ms = infer_ultralytics(model_obj, img_np, conf=conf)
    elif model_name == "Faster-RCNN":
        boxes, scores, labels, infer_ms = infer_torchvision(model_obj, img_np, conf=conf, sz=None)
    else:
        boxes, scores, labels, infer_ms = infer_torchvision(model_obj, img_np, conf=conf, sz=320)

    total_ms = (time.perf_counter() - preprocess_start) * 1000.0
    postprocess_ms = max(0.0, total_ms - infer_ms)

    detections = []
    for box, score, lbl in zip(boxes, scores, labels):
        cls_id = int(lbl)
        cls_name = CLASS_NAMES[cls_id] if 0 <= cls_id < NUM_CLASSES else "Unknown"
        detections.append({
            "class": cls_name,
            "class_id": cls_id,
            "confidence": float(score),
            "bbox": [float(box[0]), float(box[1]), float(box[2]), float(box[3])],
        })

    metrics = {
        "preprocess_ms": round(max(0.0, total_ms - infer_ms - postprocess_ms), 2),
        "inference_ms": round(float(infer_ms), 2),
        "postprocess_ms": round(float(postprocess_ms), 2),
        "total_ms": round(float(total_ms), 2),
        "fps": round(1000.0 / total_ms, 2) if total_ms > 0 else 0.0,
        "objects_found": len(detections),
        "avg_confidence": round(float(np.mean(scores)), 3) if len(scores) else 0.0,
        "max_confidence": round(float(np.max(scores)), 3) if len(scores) else 0.0,
    }

    return boxes, scores, labels, detections, metrics
