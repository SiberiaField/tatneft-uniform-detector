import numpy as np
import cv2

cfg = {
     'confidence': 0.5,
     'iou': 0.7,
     'max_wh_aspect': 10,
     'min_w_px': 30,
     'min_max_px': 30
}

def postprocess(pred: np.ndarray, ratio: float, dwdh: tuple) -> np.ndarray:
    # pred shape: [5, 12096] => transpose to [12096, 5]
    data = pred.T
    # Confidence filtering
    scores_all = data[:, 4:]
    max_scores = np.max(scores_all, axis=1)
    mask = max_scores >= cfg['confidence']
    if not np.any(mask):
        return None
    selected = data[mask]
    scores = max_scores[mask]

    # Convert xywh to xyxy
    xywh = selected[:, :4]
    x, y, w, h = xywh.T
    boxes = np.stack([x - w/2, y - h/2, x + w/2, y + h/2], axis=1)

    # Non-Maximum Suppression
    indices = cv2.dnn.NMSBoxes(boxes.tolist(), scores.tolist(), cfg['confidence'], cfg['iou'])
    if len(indices) == 0:
        return None
    idx = np.array(indices).flatten()
    boxes = boxes[idx]
    scores = scores[idx]

    # Reverse scaling (letterbox)
    dw, dh = dwdh
    boxes -= np.array([dw, dh, dw, dh])
    boxes /= ratio
    boxes = np.rint(boxes).astype(int)

    # --- FILTER SMALL & HORIZONTAL BOXES ---
    w = np.maximum(0, boxes[:, 2] - boxes[:, 0])
    h = np.maximum(0, boxes[:, 3] - boxes[:, 1])

    aspect = w / (h + 1e-6)   # >1 — горизонтальные
    keep = (np.maximum(w, h) >= cfg["min_max_px"]) & (aspect <= cfg["max_wh_aspect"]) & (w >= cfg["min_w_px"])

    boxes = boxes[keep]
    scores = scores[keep]

    if boxes.shape[0] == 0:
        return None
    # --------------------------------------

    # Stack [x0, y0, x1, y1, score]
    return np.column_stack([boxes, scores])