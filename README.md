[![PyPI version](https://img.shields.io/pypi/v/meter-digits-recognizer)](https://pypi.org/project/meter-digits-recognizer/)
[![Python](https://img.shields.io/pypi/pyversions/meter-digits-recognizer)](https://pypi.org/project/meter-digits-recognizer/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Pytest](https://github.com/ardiloot/meter-digits-recognizer/actions/workflows/pytest.yml/badge.svg)](https://github.com/ardiloot/meter-digits-recognizer/actions/workflows/pytest.yml)
[![Pre-commit](https://github.com/ardiloot/meter-digits-recognizer/actions/workflows/pre-commit.yml/badge.svg)](https://github.com/ardiloot/meter-digits-recognizer/actions/workflows/pre-commit.yml)
[![Publish to PyPI](https://github.com/ardiloot/meter-digits-recognizer/actions/workflows/publish.yml/badge.svg)](https://github.com/ardiloot/meter-digits-recognizer/actions/workflows/publish.yml)

# Meter digits recognizer

Recognizes individual digits on mechanical water, gas, and electricity meters using a small neural network implemented purely in NumPy.

![Sample predictions for digits 0 to 9 and an unreadable turning wheel](https://raw.githubusercontent.com/ardiloot/meter-digits-recognizer/master/example_output.png)

- **Minimal runtime:** depends only on `numpy` — no OpenCV, PyTorch, or ONNX runtime required, so it installs cleanly without compiling (including on Alpine Linux and ARM).
- **11 classes:** predicts `0`–`9`, or `NOT_READABLE` (`10`) when a digit is unclear or mid-rollover.
- **Modern & typed:** supports Python 3.12+ and ships inline type annotations (`py.typed`).

To read a whole meter automatically in Home Assistant, see [ha-automatic-meter-reader](https://github.com/ardiloot/ha-automatic-meter-reader), which bundles this model.

## Install

```shell
pip install meter-digits-recognizer
```

Requires Python 3.12 or newer.

## Usage

`MeterDigitsRecognizer.run()` accepts any iterable of BGR `(H, W, 3)` images (any resolution) and returns `(digits, confidences)` as NumPy arrays:

```python
import cv2  # or any image loader
from meter_digits_recognizer import NOT_READABLE, MeterDigitsRecognizer

recognizer = MeterDigitsRecognizer()
image = cv2.imread("images/0/1_hot_water_meter_20210212_065239.jpg")
assert image is not None

digits, confidences = recognizer.run([image])
if digits[0] == NOT_READABLE:
    print("Not readable")
else:
    print(f"Digit {digits[0]}, confidence {confidences[0]:.0%}")  # Digit 0, confidence 100%
```

If you use Pillow instead of OpenCV, convert RGB to BGR:

```python
import numpy as np
from PIL import Image

image = np.asarray(Image.open("digit.jpg").convert("RGB"))[..., ::-1]
```

## Training

The [images](https://github.com/ardiloot/meter-digits-recognizer/tree/master/images) directory contains 2,004 labeled digit crops sorted into folders `0`–`9` and `10` (unreadable). To retrain the network on CPU and export `meter_digits_recognizer/model.npz`:

```shell
uv run --group train train.py
```

To use a retrained model in `ha-automatic-meter-reader`, copy `meter_digits_recognizer/model.npz` to `custom_components/automatic_meter_reader/engine/model.npz` and verify it on full meter photos (higher single-digit accuracy does not always improve full-register detection).

## Development

```shell
uv sync
uv run pre-commit install
uv run pre-commit run --all-files
uv run pytest
```

CI runs `pre-commit` (file hygiene, `ruff`, `uv-lock`, and `ty`) on every push and pull request, plus `pytest` and an Alpine Linux binary-only install check on Python 3.12 and 3.15.

## Releasing

Versioning is handled automatically from git tags via `setuptools-scm`.

1. Ensure CI is green on `master`.
2. [Draft a new release](https://github.com/ardiloot/meter-digits-recognizer/releases/new) on `master` with a PEP 440 tag (e.g. `v1.0.0`) and click **Generate release notes**.
3. Click **Publish release** — GitHub runs the checks, builds the wheel and sdist, and uploads to [PyPI](https://pypi.org/project/meter-digits-recognizer/).

For pre-releases (e.g. `v1.0.0rc1`), check **Set as a pre-release** to publish to [TestPyPI](https://test.pypi.org/project/meter-digits-recognizer/) instead.

## Credits

Dataset and inspiration: [jomjol/neural-network-digital-counter-readout](https://github.com/jomjol/neural-network-digital-counter-readout).

## License

The code and packaging are licensed under the MIT License — see [LICENSE](https://github.com/ardiloot/meter-digits-recognizer/blob/master/LICENSE). Training images originating from [jomjol/neural-network-digital-counter-readout](https://github.com/jomjol/neural-network-digital-counter-readout) have no upstream license and are excluded from this grant.
