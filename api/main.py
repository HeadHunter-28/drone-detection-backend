import os
import time
import traceback
from typing import Optional
import numpy as np

from fastapi import FastAPI, File, UploadFile, HTTPException, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from utils.inference import get_models, detect_with_model, DEVICE_NAME, infer_torchvision, infer_ultralytics, boxes_to_list
from utils.visualization import decode_image, encode_image_b64, apply_auto_padding, CLASS_NAMES, NUM_CLASSES, draw_boxes_on_img
from utils.ensemble import wbf

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../models"))
YOLO_WEIGHTS  = os.path.join(BASE_DIR, "drone_yolov8s_final.pt")
DETR_WEIGHTS  = os.path.join(BASE_DIR, "best_detr.pt")
FRCNN_WEIGHTS = os.path.join(BASE_DIR, "fasterrcnn_drone.pth")
SSD_WEIGHTS   = os.path.join(BASE_DIR, "ssd_drone_model_kaggle.pth")

MODEL_ORDER = ["YOLOv8s", "RT-DETR-L", "Faster-RCNN", "SSD"]
MODEL_ALIASES = {
    "yolo": "YOLOv8s",
    "yolov8s": "YOLOv8s",
    "detr": "RT-DETR-L",
    "rtdetr": "RT-DETR-L",
    "rt-detr-l": "RT-DETR-L",
    "frcnn": "Faster-RCNN",
    "fasterrcnn": "Faster-RCNN",
    "faster-rcnn": "Faster-RCNN",
    "ssd": "SSD",
}
MODEL_KEY_MAP = {
    "YOLOv8s": "yolo",
    "RT-DETR-L": "detr",
    "Faster-RCNN": "frcnn",
    "SSD": "ssd",
}
MODEL_COLORS = {
    "YOLOv8s":    (52, 211, 153),
    "RT-DETR-L":  (251, 146, 60),
    "Faster-RCNN":(99, 102, 241),
    "SSD":        (236, 72, 153),
    "Ensemble":   (255, 215, 0),
    "Cascade":    (0, 200, 255),
}

app = FastAPI(title="Drone Detection API", version="1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

def parse_requested_models(models_raw: Optional[str], available_models: dict):
    requested = (models_raw or "all").strip().lower()
    if requested == "all":
        selected = [m for m in MODEL_ORDER if m in available_models]
        include_ensemble = True
        return selected, include_ensemble

    include_ensemble = False
    selected = []
    for token in [x.strip().lower() for x in requested.split(",") if x.strip()]:
        if token == "ensemble":
            include_ensemble = True
            continue
        mapped = MODEL_ALIASES.get(token)
        if mapped and mapped in available_models and mapped not in selected:
            selected.append(mapped)

    return selected, include_ensemble

def build_comparison(per_model_benchmark: dict, detections_by_model: dict):
    if not per_model_benchmark:
        return {
            "fastest": None,
            "most_accurate": None,
            "best_overall": None,
            "most_detections": None,
        }

    valid_models = list(per_model_benchmark.keys())
    fastest = min(valid_models, key=lambda m: per_model_benchmark[m].get("total_ms", float("inf")))
    most_accurate = max(valid_models, key=lambda m: per_model_benchmark[m].get("avg_confidence", 0.0))
    most_detections = max(valid_models, key=lambda m: len(detections_by_model.get(m, [])))

    def score(m):
        b = per_model_benchmark[m]
        speed = 1.0 / max(b.get("total_ms", 1.0), 1.0)
        conf = b.get("avg_confidence", 0.0)
        count = b.get("objects_found", 0)
        return (0.45 * speed) + (0.4 * conf) + (0.15 * min(count / 10.0, 1.0))

    best_overall = max(valid_models, key=score)
    return {
        "fastest": fastest,
        "most_accurate": most_accurate,
        "best_overall": best_overall,
        "most_detections": most_detections,
    }

@app.on_event("startup")
async def startup_event():
    get_models(YOLO_WEIGHTS, DETR_WEIGHTS, FRCNN_WEIGHTS, SSD_WEIGHTS)

@app.get("/api/health")
async def health():
    import torch
    import torchvision
    models = get_models(YOLO_WEIGHTS, DETR_WEIGHTS, FRCNN_WEIGHTS, SSD_WEIGHTS)
    return {
        "status": "ok",
        "device": DEVICE_NAME,
        "models_loaded": list(models.keys()),
        "pytorch": torch.__version__,
        "torchvision": torchvision.__version__,
    }

@app.post("/detect")
async def detect_endpoint(
    image: UploadFile = File(...),
    models: Optional[str] = Form("all"),
    conf_threshold: float = Form(0.30),
):
    """
    Contract-aligned endpoint:
      POST /detect
      - image: uploaded file
      - models: comma-separated (e.g. "yolo,ensemble") or "all"
      - conf_threshold: float (default 0.30)
    """
    request_start = time.perf_counter()
    try:
        data = await image.read()
        img = decode_image(data)
        
        h, w = img.shape[:2]
        loaded_models = get_models(YOLO_WEIGHTS, DETR_WEIGHTS, FRCNN_WEIGHTS, SSD_WEIGHTS)
        selected_models, include_ensemble = parse_requested_models(models, loaded_models)

        if not selected_models and not include_ensemble:
            raise HTTPException(
                status_code=400,
                detail="No valid models requested. Use models=all or comma-separated: yolo,detr,frcnn,ssd,ensemble",
            )

        detections_by_model = {}
        benchmark_by_model = {}
        all_boxes, all_scores, all_labels = [], [], []

        final_img = img.copy()

        for mname in selected_models:
            model_obj = loaded_models.get(mname)
            if model_obj is None:
                continue

            boxes, scores, labels, detections, metrics = detect_with_model(
                mname, model_obj, img, conf=conf_threshold
            )
            key = MODEL_KEY_MAP[mname]
            detections_by_model[key] = detections
            benchmark_by_model[key] = metrics
            
            # Layer boxes on the final annotated image
            final_img = draw_boxes_on_img(
                final_img, boxes, scores, labels, 
                color=MODEL_COLORS[mname], 
                label_prefix=f"[{key.upper()}] "
            )

            all_boxes.append(boxes)
            all_scores.append(scores)
            all_labels.append(labels)

        if include_ensemble and all_boxes:
            t0 = time.perf_counter()
            fused_b, fused_s, fused_l = wbf(all_boxes, all_scores, all_labels)
            fusion_ms = (time.perf_counter() - t0) * 1000.0

            ensemble_detections = []
            for box, score, lbl in zip(fused_b, fused_s, fused_l):
                cls_id = int(lbl)
                cls_name = CLASS_NAMES[cls_id] if 0 <= cls_id < NUM_CLASSES else "Unknown"
                ensemble_detections.append({
                    "class": cls_name,
                    "class_id": cls_id,
                    "confidence": float(score),
                    "bbox": [float(box[0]), float(box[1]), float(box[2]), float(box[3])],
                })

            detections_by_model["ensemble"] = ensemble_detections
            benchmark_by_model["ensemble"] = {
                "fusion_ms": round(float(fusion_ms), 2),
                "total_ms": round(float(fusion_ms), 2),
                "objects_found": len(ensemble_detections),
                "avg_confidence": round(float(np.mean(fused_s)), 3) if len(fused_s) else 0.0,
                "max_confidence": round(float(np.max(fused_s)), 3) if len(fused_s) else 0.0,
            }
            
            # If ONLY ensemble requested, or as a final layer
            if len(selected_models) == 0:
                 final_img = draw_boxes_on_img(final_img, fused_b, fused_s, fused_l, color=MODEL_COLORS["Ensemble"], label_prefix="[WBF] ")

        total_request_ms = (time.perf_counter() - request_start) * 1000.0

        response = {
            "image": {
                "width": int(w),
                "height": int(h),
                "annotated_base64": f"data:image/jpeg;base64,{encode_image_b64(final_img)}",
            },
            "detections": detections_by_model,
            "benchmark": {
                "per_model": benchmark_by_model,
                "ensemble": benchmark_by_model.get("ensemble"),
                "total_request_ms": round(float(total_request_ms), 2),
            },
            "comparison": build_comparison(
                {k: v for k, v in benchmark_by_model.items() if k != "ensemble"},
                detections_by_model,
            ),
        }
        return JSONResponse(response)

    except HTTPException:
        raise
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api.main:app", host="0.0.0.0", port=8000, reload=False)

@app.post("/cascade")
async def cascade_endpoint(
    image: UploadFile = File(...),
    conf_threshold: float = Form(0.30),
):
    """
    Run the Speed-Accuracy Cascade: SSD -> WBF Ensemble
    """
    try:
        data = await image.read()
        img = decode_image(data)
        
        models = get_models(YOLO_WEIGHTS, DETR_WEIGHTS, FRCNN_WEIGHTS, SSD_WEIGHTS)
        
        fast_conf = 0.70
        preds_casc = {}
        stages_used = []
        t0_casc = time.perf_counter()

        # Stage 1: SSD
        if "SSD" in models:
            b, s, l, _ = infer_torchvision(models["SSD"], img, conf=conf_threshold, sz=320)
            preds_casc["SSD"] = (b, s, l)
            stages_used.append("SSD")
            if len(s) and s.max() >= fast_conf:
                casc_ms = (time.perf_counter() - t0_casc) * 1000
                casc_b, casc_s, casc_l = b, s, l
                casc_stopped = "Stage 1 (SSD only)"
            else:
                # Stage 2: YOLOv8s
                if "YOLOv8s" in models:
                    b2, s2, l2, _ = infer_ultralytics(models["YOLOv8s"], img, conf=conf_threshold)
                    preds_casc["YOLOv8s"] = (b2, s2, l2)
                    stages_used.append("YOLOv8s")
                    all_b2 = [v[0] for v in preds_casc.values()]
                    all_s2 = [v[1] for v in preds_casc.values()]
                    all_l2 = [v[2] for v in preds_casc.values()]
                    fb2, fs2, fl2 = wbf(all_b2, all_s2, all_l2)
                    if len(fs2) and fs2.max() >= fast_conf:
                        casc_ms = (time.perf_counter() - t0_casc) * 1000
                        casc_b, casc_s, casc_l = fb2, fs2, fl2
                        casc_stopped = "Stage 2 (SSD + YOLOv8s)"
                    else:
                        # Stage 3: RT-DETR
                        if "RT-DETR-L" in models:
                            b3, s3, l3, _ = infer_ultralytics(models["RT-DETR-L"], img, conf=conf_threshold)
                            preds_casc["RT-DETR-L"] = (b3, s3, l3)
                            stages_used.append("RT-DETR-L")
                        all_b3 = [v[0] for v in preds_casc.values()]
                        all_s3 = [v[1] for v in preds_casc.values()]
                        all_l3 = [v[2] for v in preds_casc.values()]
                        casc_b, casc_s, casc_l = wbf(all_b3, all_s3, all_l3)
                        casc_ms = (time.perf_counter() - t0_casc) * 1000
                        casc_stopped = "Stage 3 (all models)"
                else:
                    casc_ms = (time.perf_counter() - t0_casc) * 1000
                    casc_b, casc_s, casc_l = b, s, l
                    casc_stopped = "Stage 1 (SSD fallback)"
        else:
            casc_b, casc_s, casc_l = np.zeros((0, 4)), np.zeros(0), np.zeros(0, int)
            casc_ms = (time.perf_counter() - t0_casc) * 1000
            casc_stopped = "Failed (SSD not loaded)"

        casc_vis = draw_boxes_on_img(img, casc_b, casc_s, casc_l, color=MODEL_COLORS["Cascade"])
        casc_img_b64 = encode_image_b64(casc_vis)

        return JSONResponse({
            "cascade": {
                "detections": boxes_to_list(casc_b, casc_s, casc_l),
                "total_ms": round(float(casc_ms), 2),
                "count": int(len(casc_s)),
                "stages_used": stages_used,
                "stopped_at": casc_stopped,
                "annotated_image": f"data:image/jpeg;base64,{casc_img_b64}",
            }
        })
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

import tempfile
import cv2

import tempfile
import cv2
import shutil

@app.post("/detect_video")
async def detect_video_endpoint(
    video: UploadFile = File(...),
    models: Optional[str] = Form("yolo"),
    conf_threshold: float = Form(0.30),
):
    """
    Video processing endpoint:
      POST /detect_video
      - video: uploaded video file
      - models: comma-separated (e.g. "yolo")
      - conf_threshold: float (default 0.30)
    """
    request_start = time.perf_counter()
    temp_dir = tempfile.mkdtemp()
    try:
        # 1. Save uploaded video
        input_path = os.path.join(temp_dir, "input_" + video.filename)
        with open(input_path, "wb") as f:
            shutil.copyfileobj(video.file, f)

        # 2. Open video
        cap = cv2.VideoCapture(input_path)
        if not cap.isOpened():
            raise HTTPException(status_code=400, detail="Could not open video file")

        width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps    = cap.get(cv2.CAP_PROP_FPS) or 30.0
        
        # 3. Setup output video
        output_filename = "annotated_" + os.path.splitext(video.filename)[0] + ".mp4"
        output_path = os.path.join(temp_dir, output_filename)
        # Use mp4v for broad compatibility; h264/avc1 preferred if available
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

        # 4. Prepare models
        loaded_models = get_models(YOLO_WEIGHTS, DETR_WEIGHTS, FRCNN_WEIGHTS, SSD_WEIGHTS)
        selected_models, _ = parse_requested_models(models, loaded_models)
        if not selected_models:
             selected_models = ["YOLOv8s"] if "YOLOv8s" in loaded_models else []

        frame_count = 0
        total_inference_ms = 0.0
        detections_history = []

        # 5. Process frames
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            # Skip frames if needed for performance (e.g. process every 2nd frame)
            # if frame_count % 2 != 0: continue

            # For simplicity, we use the first selected model for per-frame detection in video
            # A full ensemble per-frame might be too slow for real-time
            mname = selected_models[0]
            model_obj = loaded_models.get(mname)
            
            boxes, scores, labels, detections, metrics = detect_with_model(
                mname, model_obj, frame, conf=conf_threshold
            )
            total_inference_ms += metrics["total_ms"]
            
            # Draw on frame
            annotated_frame = draw_boxes_on_img(
                frame, boxes, scores, labels, 
                color=MODEL_COLORS[mname], 
                label_prefix=f"[{mname}] "
            )
            out.write(annotated_frame)
            
            if frame_count <= 100: # Cap detections log for large videos
                detections_history.append({
                    "frame": frame_count,
                    "objects_found": len(detections)
                })

        cap.release()
        out.release()

        # 6. Read processed video back
        with open(output_path, "rb") as f:
            video_bytes = f.read()
            video_b64 = base64.b64encode(video_bytes).decode("utf-8")

        total_request_ms = (time.perf_counter() - request_start) * 1000.0

        return JSONResponse({
            "status": "success",
            "video": {
                "filename": output_filename,
                "width": width,
                "height": height,
                "frame_count": frame_count,
                "base64": f"data:video/mp4;base64,{video_b64}",
            },
            "stats": {
                "avg_inference_ms_per_frame": round(total_inference_ms / frame_count, 2) if frame_count > 0 else 0,
                "total_processing_ms": round(total_request_ms, 2),
                "fps": round(fps, 2)
            }
        })

    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)
