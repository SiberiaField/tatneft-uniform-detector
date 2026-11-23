import cv2
import numpy as np
import albumentations as A

TARGET_H = 576
TARGET_W = 1024
PAD_VAL = 114


def preprocess(image: np.ndarray):
    """
    Parameters
    ----------
    image : np.ndarray
        RGB uint8 image (H, W, 3)

    Returns
    -------
    image : np.ndarray
        float32 tensor (3, TARGET_H, TARGET_W), RGB, [0,1]

    image_params : np.ndarray
        [orig_h, orig_w, ratio, dw, dh]
    """

    orig_h, orig_w = image.shape[:2]

    # -------------------------------------------------------
    # Compute letterbox scale
    # -------------------------------------------------------

    rh = TARGET_H / orig_h
    rw = TARGET_W / orig_w
    ratio = min(rh, rw)

    new_w = int(round(orig_w * ratio))
    new_h = int(round(orig_h * ratio))

    dw = (TARGET_W - new_w) / 2
    dh = (TARGET_H - new_h) / 2

    # -------------------------------------------------------
    # Resize
    # -------------------------------------------------------

    image = cv2.resize(
        image,
        (new_w, new_h),
        interpolation=cv2.INTER_LINEAR,
    )

    # -------------------------------------------------------
    # Letterbox padding
    # -------------------------------------------------------

    left = int(np.floor(dw))
    right = int(np.ceil(dw))
    top = int(np.floor(dh))
    bottom = int(np.ceil(dh))

    image = cv2.copyMakeBorder(
        image,
        top,
        bottom,
        left,
        right,
        borderType=cv2.BORDER_CONSTANT,
        value=(PAD_VAL, PAD_VAL, PAD_VAL),
    )

    # -------------------------------------------------------
    # float32
    # -------------------------------------------------------

    image = image.astype(np.float32)

    # -------------------------------------------------------
    # Normalize
    # -------------------------------------------------------

    image /= 255.0

    # -------------------------------------------------------
    # HWC -> CHW
    # -------------------------------------------------------

    image = np.transpose(image, (2, 0, 1))

    image_params = (orig_h, orig_w, ratio, dw, dh)

    return image, image_params


val_transform = A.Compose([
        A.Resize(224, 224),
        A.Normalize(),
        A.ToTensorV2(),
    ])

def preprocess_classifier(image: np.ndarray):
    return val_transform(image=image)["image"].unsqueeze(0)
