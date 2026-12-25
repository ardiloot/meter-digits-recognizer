"""Tests for the recognizer."""

import re
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from meter_digits_recognizer import NOT_READABLE, Image, MeterDigitsRecognizer, prepare

ROOT = Path(__file__).parent.parent
TEST = ROOT / "images" / "test"


def _read(path: Path) -> Image:
    image = cv2.imread(str(path))
    assert image is not None
    return image


@pytest.mark.parametrize(
    ("name", "least"),
    [
        ("water/wehrle-cold", 0.97),
        ("water/wehrle-hot", 0.97),
        ("water/lorenz", 0.95),
        ("water/badger", 0.9),
        ("water/others", 0.88),
        ("gas/elster", 0.97),
        ("gas/others", 0.94),
        ("electricity/fae", 0.8),
        ("electricity/others", 0.94),
        ("counters/odometers", 0.9),
        ("counters/others", 0.94),
        ("hard-cases", 0.7),
    ],
)
def test_digits(name: str, least: float) -> None:
    """Digits that the network was not trained with are recognized, also those of other meters."""
    files = sorted((TEST / name).glob("*/*.jpg"))
    digits, _ = MeterDigitsRecognizer().run(_read(file) for file in files)
    assert np.mean(digits == [int(file.parent.name) for file in files]) > least


def test_confidence() -> None:
    """It is hardly ever sure of a wrong answer."""
    files = [file for file in sorted(TEST.rglob("*.jpg")) if "no-digit" not in file.parts]
    digits, confidences = MeterDigitsRecognizer().run(_read(file) for file in files)
    assert np.mean((digits != [int(file.parent.name) for file in files]) & (confidences > 0.9)) < 0.02
    assert confidences.max() <= 1


def test_no_digit() -> None:
    """It is not sure of a digit where there is none."""
    digits, confidences = MeterDigitsRecognizer().run(_read(file) for file in sorted(TEST.glob("no-digit/10/*.jpg")))
    assert np.mean((digits < NOT_READABLE) & (confidences > 0.9)) < 0.02


def test_split() -> None:
    """No photo and no car is both in the training and in the test."""
    photo = re.compile(r"(trodo-|electricity-fae-)?\d+(?=[abc]?-)")
    train, test = (
        {found[0] for file in (ROOT / "images" / part).rglob("*.jpg") if (found := photo.match(file.name))}
        for part in ("train", "test")
    )
    assert train
    assert test
    assert not train & test


def test_no_copies() -> None:
    """No picture looks nearly the same as another one, because a copy of a training picture makes a test too easy."""
    subprocess.run([sys.executable, ROOT / "duplicates.py"], check=True)


def test_any_number_of_images() -> None:
    """The result does not depend on how many images are read at once."""
    images = [_read(file) for file in sorted(TEST.glob("water/others/*/*.jpg"))[::4]]
    recognizer = MeterDigitsRecognizer()
    digits, confidences = recognizer.run(images)
    assert digits.shape == confidences.shape == (len(images),)
    alone = [recognizer.run([image]) for image in images]
    np.testing.assert_array_equal(digits, [digit for [digit], _ in alone])
    np.testing.assert_allclose(confidences, [confidence for _, [confidence] in alone], atol=1e-5)
    assert [len(result) for result in recognizer.run([])] == [0, 0]


@pytest.mark.parametrize("size", [(32, 20), (90, 61), (17, 9)])
def test_prepare(size: tuple[int, int]) -> None:
    """Images are resized like OpenCV does."""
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
