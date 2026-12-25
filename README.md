[![PyPI version](https://img.shields.io/pypi/v/meter-digits-recognizer)](https://pypi.org/project/meter-digits-recognizer/)
[![Python](https://img.shields.io/pypi/pyversions/meter-digits-recognizer)](https://pypi.org/project/meter-digits-recognizer/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Pytest](https://github.com/ardiloot/meter-digits-recognizer/actions/workflows/pytest.yml/badge.svg)](https://github.com/ardiloot/meter-digits-recognizer/actions/workflows/pytest.yml)
[![Pre-commit](https://github.com/ardiloot/meter-digits-recognizer/actions/workflows/pre-commit.yml/badge.svg)](https://github.com/ardiloot/meter-digits-recognizer/actions/workflows/pre-commit.yml)
[![Publish to PyPI](https://github.com/ardiloot/meter-digits-recognizer/actions/workflows/publish.yml/badge.svg)](https://github.com/ardiloot/meter-digits-recognizer/actions/workflows/publish.yml)

# Meter digits recognizer

Reads single digits of mechanical water, gas, and electricity meters, with a small neural network that needs only NumPy.

![The digits 0 to 9 and a turning wheel, from different meters, each with the answer and its confidence](https://raw.githubusercontent.com/ardiloot/meter-digits-recognizer/master/example_output.png)

- **Easy to install:** no OpenCV, PyTorch, or ONNX, and nothing to compile, also on Alpine Linux and 64-bit ARM.
- **Fast:** a meter with 7 digits takes about 8 ms on a laptop (Intel Core i7-10750H).
- **Careful:** every answer has a confidence, and it can also be *not readable*.

It does not find the digits on a photo. For that, see [ha-automatic-meter-reader], which reads whole meters in Home Assistant with this package.

## Install

```shell
pip install meter-digits-recognizer
```

Requires Python 3.12 or newer. Type hints are included.

## Usage

```python
import numpy as np
from meter_digits_recognizer import NOT_READABLE, MeterDigitsRecognizer
from PIL import Image  # pip install pillow, or use any other image loader

recognizer = MeterDigitsRecognizer()
image = np.asarray(Image.open("digit.jpg").convert("RGB"))[..., ::-1]  # RGB to BGR

digits, confidences = recognizer.run([image])  # One or more images
if digits[0] == NOT_READABLE:
    print("Not readable")
else:
    print(f"Digit {digits[0]}, confidence {confidences[0]:.0%}")  # Digit 7, confidence 100%
```

- **Images** are NumPy arrays of any size, with values from 0 to 255 and the colors in the order blue, green, red (BGR). Images from OpenCV already have this order.
- **Cut out** every digit on its own, so that it is in the middle and fills most of the height. For a first try, take a picture from [images/test].
- **Confidence** goes from 0 to 1, and you can take it literally: of the answers with about 0.9, nine of ten are right. If a wrong digit is worse than none, ignore answers below 0.9. That leaves out about 7% of the digits on meters it has never seen, and less than 1% on those it knows.

## Accuracy

Measured with [evaluate.py] on pictures that are not in the training:

| Pictures | Number | Right | Wrong but sure |
| --- | ---: | ---: | ---: |
| Meters it has never seen | 543 | 98.7% | 0.0% |
| Meters it knows, on other photos | 443 | 99.5% | 0.0% |
| Four of these, only difficult pictures | 38 | 100.0% | 0.0% |
| Places without a digit | 595 | 99.7% | 0.3% |

*Wrong but sure* is a wrong answer with a confidence of 0.9 or more. Where there is no digit, any answer below that counts as right.

Most of the errors on meters it has never seen are digits that it calls not readable. Of 18 wheels that stand between two digits, it recognized 17 as not readable.

## Training

The network learns from the pictures in [images/train], and from digits that [wheels.py] draws. These help it with meters it has never seen. [images/SOURCES.md] tells where the pictures come from, and how to name new ones.

```shell
uv run duplicates.py --delete  # After adding pictures: remove those that look nearly the same
uv run --group train train.py --output new.npz  # Takes about 10 hours
uv run evaluate.py meter_digits_recognizer/model.npz new.npz  # Compare it with the current network
```

With an NVIDIA graphics card, it takes only about an hour, but needs another version of PyTorch:

```shell
uv sync --group train
uv pip install --upgrade torch --torch-backend=auto
uv run --no-sync train.py --output new.npz
```

Before a new network replaces `meter_digits_recognizer/model.npz`, also check it on photos of whole meters in [ha-automatic-meter-reader]: reading single digits better does not always mean finding them better.

## Development

```shell
uv sync
uv run pre-commit install  # Run the checks before every commit
uv run pre-commit run --all-files  # Run them now
uv run pytest
```

GitHub runs the checks for every pull request and on `master`, and the tests with Python 3.12 and 3.15. It also makes sure that the package installs on Alpine Linux without compiling.

## Releasing

The version comes from the git tag.

1. Wait until all checks are green on `master`.
2. [Draft a new release] on `master` with a tag like `v1.0.0`, and click **Generate release notes**.
3. Click **Publish release**. GitHub runs the checks, builds the package, and uploads it to [PyPI].

To try a release first, use a tag like `v1.0.0rc1` and check **Set as a pre-release**. It then goes to [TestPyPI] instead.

## Credits

Inspired by [jomjol/neural-network-digital-counter-readout]. Thanks to everyone who shares photos of meters: they are listed in [images/SOURCES.md].

## License

The code, the network, and the author's own pictures have the [MIT License]. The pictures of others keep their own licenses, see [images/SOURCES.md], and are not part of the package on PyPI.

[Draft a new release]: https://github.com/ardiloot/meter-digits-recognizer/releases/new
[evaluate.py]: https://github.com/ardiloot/meter-digits-recognizer/blob/master/evaluate.py
[ha-automatic-meter-reader]: https://github.com/ardiloot/ha-automatic-meter-reader
[images/SOURCES.md]: https://github.com/ardiloot/meter-digits-recognizer/blob/master/images/SOURCES.md
[images/test]: https://github.com/ardiloot/meter-digits-recognizer/tree/master/images/test
[images/train]: https://github.com/ardiloot/meter-digits-recognizer/tree/master/images/train
[jomjol/neural-network-digital-counter-readout]: https://github.com/jomjol/neural-network-digital-counter-readout
[MIT License]: https://github.com/ardiloot/meter-digits-recognizer/blob/master/LICENSE
[PyPI]: https://pypi.org/project/meter-digits-recognizer/
[TestPyPI]: https://test.pypi.org/project/meter-digits-recognizer/
[wheels.py]: https://github.com/ardiloot/meter-digits-recognizer/blob/master/wheels.py
