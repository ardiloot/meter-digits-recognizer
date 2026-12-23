"""Tests for the recognizer."""

import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from meter_digits_recognizer import Image, MeterDigitsRecognizer, prepare

IMAGES = Path(__file__).parent.parent / "images"


def _read(path: Path) -> Image:
    image = cv2.imread(str(path))
    assert image is not None
    return image


@pytest.mark.parametrize("digit", range(11))
def test_digits(digit: int) -> None:
    """Most images are recognized. The rest are very dark, or show two halves of digits."""
    files = sorted((IMAGES / str(digit)).glob("*.jpg"))[::5]
    digits, confidences = MeterDigitsRecognizer().run(_read(file) for file in files)
    assert np.mean(digits == digit) > 0.85
    assert np.median(confidences) > 0.95
    assert confidences.max() <= 1


def test_any_number_of_images() -> None:
    """The result does not depend on how many images are read at once."""
    images = [_read(file) for file in sorted(IMAGES.glob("5/*.jpg"))[:40]]
    recognizer = MeterDigitsRecognizer()
    digits, confidences = recognizer.run(images)
    assert digits.shape == confidences.shape == (40,)
    alone = [recognizer.run([image]) for image in images]
    np.testing.assert_array_equal(digits, [digit for [digit], _ in alone])
    np.testing.assert_allclose(confidences, [confidence for _, [confidence] in alone], atol=1e-5)
    assert [len(result) for result in recognizer.run([])] == [0, 0]


@pytest.mark.parametrize("size", [(32, 20), (90, 61), (17, 9)])
def test_prepare(size: tuple[int, int]) -> None:
    """Images are resized like those in the training."""
    image = np.random.default_rng(1).integers(0, 256, (*size, 3), dtype=np.uint8)
    np.testing.assert_allclose(prepare(image) * 255, cv2.resize(image, (20, 32)), atol=1)


def test_only_numpy() -> None:
    """The package works without OpenCV."""
    code = (
        "import sys; sys.modules['cv2'] = None; "
        "import numpy as np; from meter_digits_recognizer import MeterDigitsRecognizer; "
        "digits, confidences = MeterDigitsRecognizer().run([np.zeros((32, 20, 3), dtype=np.uint8)]); "
        "assert digits.shape == confidences.shape == (1,)"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
