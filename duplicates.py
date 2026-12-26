"""Find pictures that look nearly the same.

They teach nothing new, and a copy of a training picture makes a test too easy.

uv run duplicates.py            list them
uv run duplicates.py --delete   keep only one of them, if possible the one for training
"""

import sys
from pathlib import Path

import cv2
import numpy as np

from meter_digits_recognizer import NOT_READABLE

IMAGES = Path(__file__).parent / "images"
# How different copies may look, as a share of their contrast. With other labels, only half turned wheels are copies.
SAME_LABEL, OTHER_LABEL = 0.4, 0.25
# Pictures with less contrast than this are empty, or too dark to see anything (of 255)
EMPTY, DARK = 12, 3
# Copies are about as bright (of 255)
BRIGHTNESS = 40


def load(file: Path) -> np.ndarray:
    """Return a small picture of the digit without its surroundings. Noise and sharpness do not matter."""
    image = cv2.imread(str(file))
    assert image is not None
    top, left = (image.shape[0] - 64) // 2, (image.shape[1] - 40) // 2
    image = cv2.GaussianBlur(image[top : top + 64, left : left + 40].astype(np.float32), (0, 0), 1.5)
    return cv2.resize(image, (10, 16), interpolation=cv2.INTER_AREA)


def compare(pictures: np.ndarray, least: np.ndarray) -> np.ndarray:
    """Return how different each two pictures look, as a share of their contrast, or of the least one that counts.

    It does not matter if one is moved by a tenth of its width.
    """

    def without_mean(x: np.ndarray) -> np.ndarray:
        return (x - x.mean((1, 2), keepdims=True)).reshape(len(x), -1)

    whole = without_mean(pictures)
    contrast = (whole**2).sum(1)
    around = np.pad(pictures, ((0, 0), (1, 1), (1, 1), (0, 0)), mode="edge")
    result = np.full((len(pictures), len(pictures)), np.inf, np.float32)
    for down in range(3):
        for right in range(3):
            moved = without_mean(around[:, down : down + 16, right : right + 10])
            np.minimum(result, contrast[:, None] + (moved**2).sum(1) - 2 * whole @ moved.T, out=result)
    contrast = np.maximum(contrast, least**2 * whole.shape[1])
    result = np.sqrt(np.maximum(np.maximum(result, result.T), 0) / np.maximum(contrast[:, None], contrast))
    light = pictures.mean((1, 2))
    result[np.abs(light[:, None] - light).max(2) > BRIGHTNESS] = np.inf
    return result


def find_copies(files: list[Path]) -> dict[Path, Path]:
    """Return the pictures that look like an earlier one, and that one."""
    labels = np.array([int(file.parent.name) for file in files])
    different = compare(np.stack([load(file) for file in files]), np.where(labels == NOT_READABLE, EMPTY, DARK))
    different /= np.where(labels[:, None] == labels, SAME_LABEL, OTHER_LABEL)
    kept: list[int] = []
    copies = {}
    for i, file in enumerate(files):
        if kept and different[i, kept].min() < 1:
            copies[file] = files[kept[different[i, kept].argmin()]]
        else:
            kept.append(i)
    return copies


def main() -> None:
    files = sorted((IMAGES / "train").rglob("*.jpg")) + sorted((IMAGES / "test").rglob("*.jpg"))
    copies = find_copies(files)
    for file, original in copies.items():
        print(file.relative_to(IMAGES), "looks like", original.relative_to(IMAGES))
        if "--delete" in sys.argv:
            file.unlink()
    print(f"{len(copies)} of {len(files)} pictures are copies")
    sys.exit(bool(copies) and "--delete" not in sys.argv)


if __name__ == "__main__":
    main()
