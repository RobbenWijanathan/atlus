"""One deterministic, full-network transform for training and inference."""

import numpy as np
from PIL import Image, ImageOps

PREPROCESS_VERSION = "full_network_v1"


def preprocessing_config(image_size=224):
    if not isinstance(image_size, int) or image_size < 32:
        raise ValueError("image_size must be an integer of at least 32.")
    return dict(version=PREPROCESS_VERSION, image_size=image_size,
                mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225],
                interpolation="PIL_LANCZOS", dark_threshold=32, road_threshold=8,
                padding_fraction=0.02)


def prepare_image(image_path, config=None):
    """Remove a white plotting frame, bound all roads, then pad and resize."""
    config = config or preprocessing_config()
    if config != preprocessing_config(config["image_size"]):
        raise ValueError("Unsupported preprocessing configuration; use the saved source version.")
    try:
        with Image.open(image_path) as source:
            rgba = ImageOps.exif_transpose(source).convert("RGBA")
            canvas = Image.new("RGBA", rgba.size, "white")
            canvas.alpha_composite(rgba)
            image = canvas.convert("RGB")
    except (OSError, ValueError) as exc:
        raise ValueError(f"Cannot read road image {image_path}: {exc}") from exc
    gray = np.asarray(image.convert("L"))
    dark_y, dark_x = np.where(gray < config["dark_threshold"])
    if len(dark_x) == 0:
        raise ValueError(f"Blank or unsupported image (no black map panel): {image_path}")
    # Black panel bounds remove white outer plotting margins. Already-cleaned
    # black-background images keep their entire canvas, including edge roads.
    border = np.concatenate([gray[0], gray[-1], gray[:, 0], gray[:, -1]])
    if np.mean(border > 245) > 0.95:
        image = image.crop((int(dark_x.min()), int(dark_y.min()),
                            int(dark_x.max()) + 1, int(dark_y.max()) + 1))
    gray = np.asarray(image.convert("L"))
    road_y, road_x = np.where(gray > config["road_threshold"])
    if len(road_x) == 0 or gray.max() - gray.min() < 16:
        raise ValueError(f"Blank image or no visible road contrast: {image_path}")
    image = image.crop((int(road_x.min()), int(road_y.min()),
                        int(road_x.max()) + 1, int(road_y.max()) + 1))
    side = max(image.size)
    pad = max(2, round(side * config["padding_fraction"]))
    square = Image.new("RGB", (side + 2 * pad, side + 2 * pad), "black")
    square.paste(image, ((square.width - image.width) // 2,
                         (square.height - image.height) // 2))
    return square.resize((config["image_size"],) * 2, Image.Resampling.LANCZOS)


def image_tensor(image_path, config):
    """ImageNet normalization without torchvision's default center crop."""
    import torch
    pixels = np.asarray(prepare_image(image_path, config), dtype=np.float32) / 255.0
    pixels = (pixels - np.asarray(config["mean"], dtype=np.float32)) / np.asarray(config["std"], dtype=np.float32)
    return torch.from_numpy(pixels.transpose(2, 0, 1).copy())
