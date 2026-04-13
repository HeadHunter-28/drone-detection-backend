import cv2
import base64
import numpy as np

CLASS_NAMES = ["AirPlane", "Drone", "Helicopter"]
NUM_CLASSES = len(CLASS_NAMES)

def decode_image(file_bytes: bytes) -> np.ndarray:
    arr = np.frombuffer(file_bytes, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Could not decode image")
    return img

def apply_auto_padding(img: np.ndarray, scale_factor=0.15) -> np.ndarray:
    h, w = img.shape[:2]
    new_h, new_w = int(h / scale_factor), int(w / scale_factor)
    
    pad_h = (new_h - h) // 2
    pad_w = (new_w - w) // 2
    
    edges = np.concatenate([img[0, :], img[-1, :], img[:, 0], img[:, -1]], axis=0)
    bg_color = np.median(edges, axis=0).astype(np.uint8).tolist()
    
    padded = cv2.copyMakeBorder(
        img, 
        pad_h, new_h - h - pad_h,
        pad_w, new_w - w - pad_w,
        borderType=cv2.BORDER_CONSTANT,
        value=bg_color
    )
    return padded

def encode_image_b64(img_np: np.ndarray) -> str:
    _, buf = cv2.imencode(".jpg", img_np)
    return base64.b64encode(buf).decode("utf-8")

def draw_boxes_on_img(img: np.ndarray, boxes, scores, labels, color=(52, 211, 153), label_prefix="") -> np.ndarray:
    vis = img.copy()
    bgr_color = (color[2], color[1], color[0])
    for box, score, lbl in zip(boxes, scores, labels):
        cls = int(lbl)
        name = CLASS_NAMES[cls] if 0 <= cls < NUM_CLASSES else "?"
        x1, y1, x2, y2 = int(box[0]), int(box[1]), int(box[2]), int(box[3])
        cv2.rectangle(vis, (x1, y1), (x2, y2), bgr_color, 2)
        
        # Add a subtle background for text readability
        text = f"{label_prefix}{name} {score:.2f}"
        (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        cv2.rectangle(vis, (x1, y1 - th - 10), (x1 + tw + 4, y1), bgr_color, -1)
        cv2.putText(vis, text, (x1 + 2, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
    return vis
