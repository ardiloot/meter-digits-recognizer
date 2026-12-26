"""Measure how good the network is, on pictures it was not trained with.

uv run evaluate.py                    the network of this package
uv run evaluate.py old.npz new.npz    compare others
"""

import sys
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from meter_digits_recognizer import Image, MeterDigitsRecognizer

TEST = Path(__file__).parent / "images" / "test"
SURE = 0.9


def full_contrast(image: Image) -> Image:
    """What the Home Assistant integration does with every digit."""
    small = cv2.resize(image, (20, 32), interpolation=cv2.INTER_AREA)
    gray = small @ np.array([0.114, 0.587, 0.299])
    dark, bright = gray.min(), np.percentile(gray, 90)
    return ((image - dark) / max(bright - dark, 1) * 255).clip(0, 255)


def main(models: list[str]) -> None:
    files = sorted(TEST.rglob("*.jpg"))
    images = [image for file in files if (image := cv2.imread(str(file))) is not None]
    digits = np.array([int(file.parent.name) for file in files])
    folders = np.array([file.parent.parent.relative_to(TEST).as_posix() for file in files])
    empty = folders == "no-digit"
    unknown = np.array([folder.endswith(("others", "odometers")) for folder in folders])
    groups = {folder: folders == folder for folder in np.unique(folders)}
    groups |= {"unknown meters": unknown, "known meters": ~(unknown | empty | (folders == "hard-cases"))}

    for model in models or [None]:
        recognizer = MeterDigitsRecognizer(model)
        columns = []
        for changed in (images, [full_contrast(image) for image in images]):
            found, confidences = recognizer.run(changed)
            wrong = (found != digits) & (confidences >= SURE)
            # Where no digit is, any answer is right as long as it is not sure
            columns += [np.where(empty, ~wrong, found == digits), wrong]
        print(f"\n{model or 'This package'}\n{'':25}{'as it is':^27}{'full contrast':^27}")
        print(f"{'pictures':>25}" + f"{'right':>10}{'wrong but sure':>17}" * 2)
        for name, group in groups.items():
            shares = [f"{column[group].mean():.1%}" for column in columns]
            print(f"{name:18}{group.sum():7}{shares[0]:>10}{shares[1]:>17}{shares[2]:>10}{shares[3]:>17}")
        start = perf_counter()
        for _ in range(10):
            recognizer.run(images[:7])
        print(f"A meter of 7 digits takes {(perf_counter() - start) * 100:.0f} ms")


if __name__ == "__main__":
    main(sys.argv[1:])
