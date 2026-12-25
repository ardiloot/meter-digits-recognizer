"""Recognize the digits of utility meters."""

from collections.abc import Iterable
from itertools import batched
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

__all__ = ["NOT_READABLE", "MeterDigitsRecognizer"]

type Image = NDArray[np.integer[Any] | np.floating[Any]]
type Floats = NDArray[np.float32]

WIDTH, HEIGHT = 20, 32  # of the images the network was trained with
NOT_READABLE = 10


class MeterDigitsRecognizer:
    """A small neural network that tells which digit an image shows."""

    def __init__(self, model_file: str | Path | None = None) -> None:
        """Load the network of this package, or another one that train.py saved."""
        with np.load(model_file or Path(__file__).with_name("model.npz")) as model:
            layers = [(model[f"conv{i}_w"], model[f"conv{i}_b"]) for i in range(6)]
            self._weights, self._bias = model["fc_w"], model["fc_b"]
        # One row for each value of a 3x3 window, one column for each filter
        self._layers = [(weights.transpose(2, 3, 1, 0).reshape(-1, len(bias)), bias) for weights, bias in layers]

    def run(self, images: Iterable[Image]) -> tuple[NDArray[np.intp], Floats]:
        """Return the digit (0 to 9, or NOT_READABLE) and the confidence (0 to 1) for every image.

        Each image shows one digit. It can have any size, and must be BGR, as OpenCV reads it.
        """
        scores = [np.empty((0, NOT_READABLE + 1), dtype=np.float32)]
        for batch in batched(images, 32):  # A few at a time needs less memory
            x = np.stack([prepare(image) for image in batch])
            for i, layer in enumerate(self._layers):
                x = _convolve(x, *layer)
                if i % 2:
                    x = _pool(x)
            x = x.transpose(0, 3, 1, 2).reshape(len(x), -1)  # The order in which it was trained
            scores.append(x @ self._weights.T + self._bias)
        x = np.concatenate(scores)
        x = np.exp(x - x.max(axis=1, keepdims=True))
        x /= x.sum(axis=1, keepdims=True)
        return x.argmax(axis=1), x.max(axis=1)


def prepare(image: Image) -> Floats:
    """Resize an image like cv2.resize does, and scale it to 0 to 1. The training does the same."""
    x = image.astype(np.float32)
    for axis, size in enumerate((HEIGHT, WIDTH)):
        last = x.shape[axis] - 1
        place = ((np.arange(size) + 0.5) * (last + 1) / size - 0.5).clip(0, last)
        before = place.astype(int)
        share = np.expand_dims(place - before, (1, 2) if axis == 0 else 1).astype(np.float32)
        after = np.minimum(before + 1, last)
        x = x.take(before, axis) * (1 - share) + x.take(after, axis) * share
    return x / np.float32(255)


def _convolve(x: Floats, weights: Floats, bias: Floats) -> Floats:
    """Apply a 3x3 convolution and ReLU."""
    count, height, width, _ = x.shape
    x = np.pad(x, ((0, 0), (1, 1), (1, 1), (0, 0)))
    windows = np.lib.stride_tricks.sliding_window_view(x, (3, 3), axis=(1, 2)).transpose(0, 1, 2, 4, 5, 3)
    x = windows.reshape(-1, len(weights)) @ weights + bias
    return np.maximum(x, 0, out=x).reshape(count, height, width, -1)


def _pool(x: Floats) -> Floats:
    """Keep the largest of every 2x2 values."""
    x = np.maximum(x[:, :-1:2], x[:, 1::2])
    return np.maximum(x[:, :, :-1:2], x[:, :, 1::2])
