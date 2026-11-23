from dataclasses import dataclass
from pathlib import Path
import os
import supervision as sv
import random

import matplotlib.pyplot as plt

import cv2
from PIL import Image
import numpy as np
import onnxruntime as ort
from preprocess import preprocess, preprocess_classifier
from postprocess import postprocess

import albumentations as A
from albumentations.core.transforms_interface import ImageOnlyTransform
from skimage.exposure import match_histograms
from torch.utils.data import Dataset
import torch

from sort.sort import Sort as SortTracker


class BinaryCropDataset(Dataset):
    def __init__(
        self,
        positive_dir,
        negative_dir,
        transform=None
    ):
        self.samples = []

        # positive class = 1
        for fname in os.listdir(positive_dir):
            if fname.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
                self.samples.append(
                    (os.path.join(positive_dir, fname), 1)
                )

        # negative class = 0
        for fname in os.listdir(negative_dir):
            if fname.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
                self.samples.append(
                    (os.path.join(negative_dir, fname), 0)
                )

        self.transform = transform


    def __len__(self):
        return len(self.samples)


    def __getitem__(self, idx):
        path, label = self.samples[idx]

        image = Image.open(path).convert("RGB")

        if self.transform is not None:
            image = self.transform(image)

        label = torch.tensor(
            label,
            dtype=torch.float32
        )

        return image, label

    

def draw_boxes(image, detections):
    """
    image: BGR np.ndarray исходного размера
    detections: [[x1, y1, x2, y2, score], ...]
    """

    if detections is None:
        return image

    for x1, y1, x2, y2, score in detections:
        x1, y1, x2, y2 = map(int, [x1, y1, x2, y2])

        color = (0, 255, 0) if score >= 0.5 else (0, 0, 255)

        cv2.rectangle(
            image,
            (x1, y1),
            (x2, y2),
            color,
            2
        )

        cv2.putText(
            image,
            f"{score:.2f}",
            (x1, max(20, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2
        )

    return image



class BinaryCropDataset(Dataset):
    def __init__(
        self,
        samples,
        transform=None
    ):
        """
        samples: list of tuples
            [
                (image_path, label),
                ...
            ]

        label:
            0 - negative
            1 - positive
        """
        self.samples = samples
        self.transform = transform


    def __len__(self):
        return len(self.samples)


    def __getitem__(self, idx):
        path, label = self.samples[idx]

        image = Image.open(path).convert("RGB")
        image = np.asarray(image)
        
        if self.transform is not None:
            image = self.transform(image=image)["image"]

        label = torch.tensor(
            label,
            dtype=torch.float32
        )

        return image, label



def make_samples(dirs, cls):
    samples = []

    for dir in dirs:
        for fname in os.listdir(dir):
            if fname.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
                samples.append(
                    (os.path.join(dir, fname), cls)
                )

    return samples




class CrossHistogram(A.ImageOnlyTransform):
    def __init__(self, class0_paths, class1_paths, always_apply=False, p=0.5):
        super().__init__(always_apply, p)
        self.class0 = class0_paths
        self.class1 = class1_paths

    def apply(self, img, **params):
        image_path = Path(params["image_path"])

        class_name = image_path.parent.name

        if class_name in ("0", "class0"):
            ref_path = random.choice(self.class1)
        elif class_name in ("1", "class1"):
            ref_path = random.choice(self.class0)
        else:
            raise ValueError(f"Unknown class: {class_name}")

        ref = cv2.imread(str(ref_path))
        ref = cv2.cvtColor(ref, cv2.COLOR_BGR2RGB)

        return match_histograms(
            img,
            ref,
            channel_axis=-1
        ).astype(img.dtype)

    @property
    def targets_as_params(self):
        return ["image_path"]


@dataclass
class TrackState:
    detections: int = 0
    negative: int = 0
    alarm: bool = False
    last_seen: int = 0


class Pipeline:
    def __init__(self, fps, yolo_path = "yolo8Person.onnx", classifier_path = "EfficientNetB0.pt", alarm_threshold = 0.5, min_detections_for_alarm=30):
        """Инициализация
        Parameters
        ----------
        fps: int
            fps видеоряда с которым будет работать трекер
        alarm_threshold: float
            доля детекций трека без формы для поднятия alarm
        min_detections_for_alarm: int
            минимальное количество детекций трека для поднятия alarm 
        """

        self.yolo = ort.InferenceSession(
                        yolo_path,
                        providers=["CUDAExecutionProvider", "CPUExecutionProvider"]
                    )
        
        
        self.classifier_device = "cuda" if torch.cuda.is_available() else "cpu"

        self.classifier = torch.load(classifier_path, weights_only=False).to(self.classifier_device)
        self.classifier.eval()

        self.track_stats: dict[int, TrackState] = {}
        self.alarm_threshold = alarm_threshold
        self.min_detections_for_alarm = min_detections_for_alarm
        self.track_buffer = fps * 2
        self.tracker = SortTracker(max_age=self.track_buffer, min_hits=5, iou_threshold=0.3)

    def forward(self, image, frame_id):
        """Обработка кадра
        Parameters
        ----------
        image: np.array
            rgb кадр формата [h, w, c]
        frame_id: int
            id текущего кадра, влияет на удаление устаревших детекций

        Returns
        -------
        np.array 
            2D array детекций [n, 8]
            [[x1, y1, x2, y2, track_id, class_score, alarm_score, alarm], ...]
        """
        preprocessed_image, image_data = preprocess(image)
        orig_h, orig_w, ratio, dw, dh = image_data
        preprocessed_image = np.expand_dims(preprocessed_image, 0)

        preds = self.yolo.run(
                    ["output0"],
                    {
                        "images": preprocessed_image
                    }
                )

        boxes = postprocess(preds[0][0], ratio, (dw, dh))

        if boxes is None:
            return []

        boxes = boxes[
            (boxes[:, 2] - boxes[:, 0] > 50) &
            (boxes[:, 3] - boxes[:, 1] > 50)
        ]

        tracked_detections = self.tracker.update(boxes) # array([[x, y, x, y, id] ...])

        detections = np.empty((0, 9))
        for x1, y1, x2, y2, tid in tracked_detections:
            #классификатор
            x1, y1, x2, y2, tid = map(int, [x1, y1, x2, y2, tid])
            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(image.shape[1], x2)
            y2 = min(image.shape[0], y2)
            crop = image[y1:y2, x1:x2]

            preprocessed_crop = preprocess_classifier(crop).to(self.classifier_device)

            with torch.no_grad():
                uniform_output, visibility_output = self.classifier(preprocessed_crop)

            uniform_score = torch.sigmoid(uniform_output).item()
            visibility_score = torch.sigmoid(visibility_output).item()

            #логика статистики трекера
            is_negative = uniform_score < 0.5
            is_visible = visibility_score > 0.7 

            if self.track_stats.get(tid) is None:
                self.track_stats[tid] = TrackState()

            self.track_stats[tid].detections += 1
            self.track_stats[tid].negative += int(is_negative and is_visible)
            self.track_stats[tid].last_seen = frame_id

            alarm_score = self.track_stats[tid].negative / self.track_stats[tid].detections

            if  alarm_score > self.alarm_threshold\
                and self.track_stats[tid].detections > self.min_detections_for_alarm:
                self.track_stats[tid].alarm = True

            detection = np.array((x1, y1, x2, y2, tid, uniform_score, visibility_score, alarm_score, self.track_stats[tid].alarm))
            detections = np.vstack((detections, detection))

        #удаление потерянных треков. По памяти 0(2N)
        if frame_id % self.track_buffer == 0:
            stale_ids = [
                tid for tid, state in self.track_stats.items()
                if frame_id - state.last_seen > self.track_buffer
            ]
            for tid in stale_ids:
                del self.track_stats[tid]
            
        return detections

    def __call__(self, image, frame_id = None):
        return self.forward(image, frame_id)

    def reset_tracker(self):
        self.tracker.reset()
        self.track_stats: dict[int, TrackState] = {}

        


            
class DegradeLargeImage(ImageOnlyTransform):
    def __init__(
        self,
        min_scale: float = 0.5,
        max_scale: float = 0.8,
        req_res: int = 60,
        interpolation_down=cv2.INTER_AREA,
        interpolation_up=cv2.INTER_LINEAR,
        p: float = 0.5,
    ):
        super().__init__(p=p)
        self.min_scale = min_scale
        self.max_scale = max_scale
        self.req_res = req_res
        self.interpolation_down = interpolation_down
        self.interpolation_up = interpolation_up

    def apply(self, img, **params):
        h, w = img.shape[:2]

        if h <= self.req_res or w <= self.req_res:
            return img

        scale = random.uniform(self.min_scale, self.max_scale)

        new_h = max(1, int(h * scale))
        new_w = max(1, int(w * scale))

        img = cv2.resize(
            img,
            (new_w, new_h),
            interpolation=self.interpolation_down,
        )
        img = cv2.resize(
            img,
            (w, h),
            interpolation=self.interpolation_up,
        )

        return img

    def get_transform_init_args_names(self):
        return (
            "min_scale",
            "max_scale",
            "interpolation_down",
            "interpolation_up",
        )


        

class RandomCropSide(ImageOnlyTransform):
    def __init__(
        self,
        min_crop_ratio=0.05,
        max_crop_ratio=0.3,
        req_res=60,
        p=0.5,
    ):
        super().__init__(p=p)
        self.min_crop_ratio = min_crop_ratio
        self.max_crop_ratio = max_crop_ratio
        self.req_res = req_res

    def apply(self, img, **params):
        h, w = img.shape[:2]

        if h <= self.req_res and w <= self.req_res:
            return img

        side = random.choice(("top", "bottom", "left", "right"))

        if side in ("top", "bottom"):
            max_crop = min(
                int(h * self.max_crop_ratio),
                h - self.req_res,
            )
            if max_crop <= 0:
                return img

            min_crop = min(
                int(h * self.min_crop_ratio),
                max_crop,
            )
            crop = random.randint(min_crop, max_crop)

            if side == "top":
                return img[crop:, :]
            else:
                return img[:-crop, :]

        else:
            max_crop = min(
                int(w * self.max_crop_ratio),
                w - self.req_res,
            )
            if max_crop <= 0:
                return img

            min_crop = min(
                int(w * self.min_crop_ratio),
                max_crop,
            )
            crop = random.randint(min_crop, max_crop)

            if side == "left":
                return img[:, crop:]
            else:
                return img[:, :-crop]

    def get_transform_init_args_names(self):
        return (
            "min_crop_ratio",
            "max_crop_ratio",
            "req_res",
        )

class Detector: 
    def __init__(self, path):
        self.session = ort.InferenceSession(
            path,
            providers=["CUDAExecutionProvider", "CPUExecutionProvider"]
        )

    def __call__(self, img: np.array):
        preprocessed_image, data = preprocess(img)

        orig_h, orig_w, ratio, dw, dh,  = data

        preprocessed_image = np.expand_dims(preprocessed_image, 0)

        preds = self.session.run(
                ["output0"],
                {
                    "images": preprocessed_image
                }
            )

        boxes = postprocess(preds[0][0], ratio, (dw, dh))

        if boxes is None:
            return np.empty([0, 5])

        return boxes


def bootstrap_ci(
    y_true,
    y_pred,
    metric_fn,
    n_bootstraps=2000,
    confidence_level=0.95,
    random_state=67,
):
    rng = np.random.default_rng(random_state)

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    scores = []

    n = len(y_true)

    for _ in range(n_bootstraps):
        indices = rng.integers(0, n, size=n)

        try:
            score = metric_fn(
                y_true[indices],
                y_pred[indices],
            )
            scores.append(score)
        except ValueError:
            continue

    alpha = 1.0 - confidence_level

    lower = np.percentile(scores, 100 * alpha / 2)
    upper = np.percentile(scores, 100 * (1 - alpha / 2))

    return lower, upper



def plot_classification_metrics(
    labels,
    preds=None,
    probs=None,
    class_names=("not_visible", "is_visible"),
):
    """
    Plot classification metrics for binary classification.

    Parameters
    ----------
    labels : array-like
        Ground-truth labels, shape (N,).

    probs : array-like, optional
        Probability of positive class, shape (N,).
        Required for ROC and PR curves.

    preds : array-like, optional
        Predicted class labels, shape (N,).
        If None, calculated from probs using threshold.

    threshold : float
        Decision threshold used to convert probs -> preds.

    class_names : tuple[str, str]
        Names of classes [negative, positive].

    Returns
    -------
    fig : matplotlib.figure.Figure
        Figure containing four plots.
    """

    from sklearn.metrics import (
        confusion_matrix,
        roc_curve,
        auc,
        precision_recall_curve,
        average_precision_score,
    )

    preds = np.asarray(preds)

    # ============================================================
    # Figure
    # ============================================================

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(14, 11),
    )

    # ============================================================
    # 1. Confusion Matrix
    # ============================================================

    cm = confusion_matrix(
        labels,
        preds,
        labels=[0, 1],
    )

    ax = axes[0, 0]

    im = ax.imshow(cm)

    ax.set_title("Confusion Matrix")
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])

    ax.set_xticklabels(class_names)
    ax.set_yticklabels(class_names)

    for i in range(2):
        for j in range(2):
            value = cm[i, j]
            text_color = "white" if value < cm.max() * 0.6 else "black"
            ax.text(
                j,
                i,
                cm[i, j],
                ha="center",
                va="center",
                color=text_color,
            )

    fig.colorbar(im, ax=ax)

    # ============================================================
    # 2. Normalized Confusion Matrix
    # ============================================================

    cm_normalized = confusion_matrix(
        labels,
        preds,
        labels=[0, 1],
        normalize="true",
    )

    ax = axes[0, 1]

    im = ax.imshow(cm_normalized)

    ax.set_title("Normalized Confusion Matrix")
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])

    ax.set_xticklabels(class_names)
    ax.set_yticklabels(class_names)

    for i in range(2):
        for j in range(2):
            value = cm_normalized[i, j]

            text_color = (
                "white"
                if value < cm_normalized.max() * 0.6
                else "black"
            )
            ax.text(
                j,
                i,
                f"{cm_normalized[i, j]:.2%}",
                ha="center",
                va="center",
                color=text_color,
            )

    fig.colorbar(im, ax=ax)

    # ============================================================
    # 3. ROC Curve
    # ============================================================

    ax = axes[1, 0]

    if probs is not None:
        fpr, tpr, _ = roc_curve(
            labels,
            probs,
        )

        roc_auc = auc(fpr, tpr)

        ax.plot(
            fpr,
            tpr,
            label=f"ROC-AUC = {roc_auc:.4f}",
        )

        ax.plot(
            [0, 1],
            [0, 1],
            linestyle="--",
            label="Random",
        )

        ax.set_title("ROC Curve")
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")

        ax.legend(loc="lower right")

    else:
        ax.text(
            0.5,
            0.5,
            "ROC curve requires probabilities",
            ha="center",
            va="center",
        )

        ax.set_title("ROC Curve")

    # ============================================================
    # 4. Precision-Recall Curve
    # ============================================================

    ax = axes[1, 1]

    if probs is not None:
        precision, recall, _ = precision_recall_curve(
            labels,
            probs,
        )

        ap = average_precision_score(
            labels,
            probs,
        )

        ax.plot(
            recall,
            precision,
            label=f"AP = {ap:.4f}",
        )

        ax.set_title("Precision-Recall Curve")
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")

        ax.legend(loc="lower left")

    else:
        ax.text(
            0.5,
            0.5,
            "PR curve requires probabilities",
            ha="center",
            va="center",
        )

        ax.set_title("Precision-Recall Curve")

    # ============================================================
    # Layout
    # ============================================================

    fig.tight_layout()

    return fig