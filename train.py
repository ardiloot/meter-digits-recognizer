"""Train the network on images/train/ and on drawn digits, and save it for NumPy.

uv run --group train train.py

With an NVIDIA graphics card it takes about an hour, without one about 10 hours.
"""

import argparse
import math
import re
from copy import deepcopy
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from meter_digits_recognizer import HEIGHT, NOT_READABLE, WIDTH
from wheels import draw_many

ROOT = Path(__file__).parent
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 384
FILTERS = (32, 32, 64, 64, 128, 128)  # of the layers
# How often to show the pictures of each meter. No meter of others counts much, but many different ones together do.
SHARES = {"wehrle-cold": 0.075, "wehrle-hot": 0.075, "lorenz": 0.075, "elster": 0.075}
SHARES |= {"badger": 0.04, "fae": 0.04, "others": 0.175, "odometers": 0.095}
SHARES |= {"no-digit": 0.12, "drawn": 0.23}
# A digit is readable until it is this far from the middle, and turning from the second number on (1 = a whole box)
READABLE, TURNING = 0.38, 0.5


def build_network() -> nn.Sequential:
    layers: list[nn.Module] = []
    channels = 3
    for i, filters in enumerate(FILTERS):
        layers += [nn.Conv2d(channels, filters, 3, padding=1, bias=False), nn.BatchNorm2d(filters), nn.ReLU()]
        if i % 2:
            layers.append(nn.MaxPool2d(2))
        channels = filters
    pooled = channels * (HEIGHT // 8) * (WIDTH // 8)
    return nn.Sequential(*layers, nn.Flatten(), nn.Dropout(0.4), nn.Linear(pooled, NOT_READABLE + 1))


def shown_on(file: Path) -> str:
    """Return the wheel of a meter, the photo, or the car that a picture is from: its name without the last number."""
    return file.stem if "no-digit" in file.parts else file.stem.split("_")[0].rpartition("-")[0]


def load_pictures(drawn: int) -> tuple[torch.Tensor, ...]:
    """Return the pictures, their digits, the places of these, how far the next digit is, and how often to show each.

    See images/SOURCES.md for what the names of the files tell.
    """
    files = sorted((ROOT / "images" / "train").rglob("*.jpg"))
    known = [re.fullmatch(r".*_([+-]\d+)(?:_(\d+))?", file.stem) for file in files]
    pictures, digits, places, distances = draw_many(drawn)
    pictures = np.concatenate([[cv2.imread(str(file)) for file in files], pictures[..., ::-1]])
    digits = np.concatenate([[int(file.parent.name) for file in files], digits])
    places = np.concatenate([[int(match[1]) / 100 if match else np.nan for match in known], places])
    distances = np.concatenate([[int(match[2]) / 100 if match and match[2] else np.inf for match in known], distances])
    places[digits == NOT_READABLE] = 0

    meters = np.array([file.parent.parent.name for file in files] + ["drawn"] * drawn)
    wheels = np.array([shown_on(file) for file in files] + ["drawn"] * drawn)
    assert set(meters) == set(SHARES), "Every meter needs a share"
    often = np.zeros(len(digits))
    for meter, share in SHARES.items():
        print(f"{(meters == meter).sum():6} {meter}")
        for digit in range(NOT_READABLE + 1):
            same = np.flatnonzero((meters == meter) & (digits == digit))
            # All digits as often. A few wheels that are not readable are not worth that much.
            rare = 0.3 if digit == NOT_READABLE and len(same) < 10 else 1
            # A wheel with many different pictures is not that much more important than the others
            _, wheel, count = np.unique(wheels[same], return_inverse=True, return_counts=True)
            often[same] = share * rare / np.sqrt(count)[wheel] / max(1, np.sqrt(count).sum())
    numbers = (torch.from_numpy(values.astype(np.float32)) for values in (places, distances, often))
    data = torch.from_numpy(pictures).permute(0, 3, 1, 2).contiguous(), torch.from_numpy(digits), *numbers
    return tuple(values.to(DEVICE) for values in data)


def between(low: float, high: float) -> torch.Tensor:
    """Return a random number for every picture."""
    return torch.rand(BATCH_SIZE, 1, 1, 1, device=DEVICE) * (high - low) + low


def normal(size: float) -> torch.Tensor:
    """Return a random number for every picture, mostly close to 0."""
    return torch.randn(BATCH_SIZE, 1, 1, 1, device=DEVICE).clamp(-2.5, 2.5) * size


def some(share: float) -> torch.Tensor:
    """Choose some of the pictures."""
    return torch.rand(BATCH_SIZE, 1, 1, 1, device=DEVICE) < share


def move(
    pictures: torch.Tensor, digits: torch.Tensor, places: torch.Tensor, distances: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Move, turn and resize the pictures, and return them with the right answers.

    A digit that is far from the middle is on a turning wheel, or the picture shows the space between two wheels.
    """
    digit, known, places, distances = (
        values[:, None, None, None]
        for values in (digits < NOT_READABLE, ~places.isnan(), places.nan_to_num(0), distances)
    )
    down, right = between(-0.18, 0.18) * torch.where(known, 1, 0.4), between(-0.2, 0.2)
    down = torch.where(some(0.2) & digit & distances.isfinite(), down.sign() * between(0.2, 0.7), down)
    right = torch.where(some(0.15) & digit, right.sign() * between(0.2, 0.6), right)
    down = down * torch.where(digit, 1, 0.25)
    # Not so far that the next digit could be readable. Something can hide it, so the answer is not known.
    far = (places - down).abs()
    down = torch.where((far > distances / 2) & (far > distances - TURNING), 0, down)

    aside = some(0.35)  # A camera that looks from far aside or from above
    zoom, wide = normal(0.08).exp(), normal(0.05).exp() * torch.where(aside, normal(0.09).exp(), 1)
    angle, slant = normal(math.radians(3.2)) * torch.where(aside, 1.7, 1), normal(0.06) + aside * normal(0.16)
    width, height = 40 / 64 * zoom * wide, 64 / 128 * zoom / wide
    across = torch.cat([angle.cos() * width, (slant - angle.sin()) * height * 2, torch.zeros_like(width)], 3)
    along = torch.cat([angle.sin() * width / 2, angle.cos() * height, torch.zeros_like(width)], 3)
    shape = [BATCH_SIZE, 3, 64, 40]
    plain, grid = (
        F.affine_grid(matrix, shape, align_corners=False)
        for matrix in (torch.eye(2, 3, device=DEVICE).expand(BATCH_SIZE, 2, 3), torch.cat([across, along], 2)[:, 0])
    )
    away = 1 + (plain * torch.cat([aside * normal(0.1), aside * normal(0.1)], 3)).sum(3, keepdim=True)
    grid = grid / away + torch.cat([right * 80 / 64, down], 3)
    x = F.grid_sample(pictures.float() / 255, grid, padding_mode="border", align_corners=False)

    far = (places - down).abs()
    turning = ((far - READABLE) / (TURNING - READABLE)).clamp(0, 1)
    turning = torch.maximum(turning, ((far - distances / 2 + 0.08) / 0.06).clamp(0, 1))  # Half way to the next digit
    turning = torch.maximum(turning, ((right.abs() - 0.28) / 0.15).clamp(0, 1))  # Half way to the next wheel
    turning = (turning * digit)[:, 0, 0]
    answers = F.one_hot(digits, NOT_READABLE + 1) * (1 - turning)
    answers[:, NOT_READABLE:] += turning
    return x, answers


def photograph(x: torch.Tensor) -> torch.Tensor:
    """Return what other cameras would see, in other light."""
    # Gamma, contrast, color, a slope, and a reflection
    x = x.clamp(1e-4, 1) ** normal(0.3).exp()
    dark, contrast = x.amin((1, 2, 3), keepdim=True), between(0.25, 1.15)
    x = (x - dark) * contrast + dark * between(0.3, 1.1) + between(0, 0.25) * some(0.3)
    x = x * (1 + torch.randn(BATCH_SIZE, 3, 1, 1, device=DEVICE) * 0.07)
    down, right = torch.linspace(-1, 1, 64, device=DEVICE)[:, None], torch.linspace(-1, 1, 40, device=DEVICE)
    x = x * (1 + some(0.4) * (between(-0.45, 0.45) * down + between(-0.45, 0.45) * right))
    far = (right - between(-1, 1)) ** 2 + (down - between(-1, 1)) ** 2
    x = x + some(0.15) * between(0.2, 0.9) * torch.exp(-far / between(0.12, 0.5) ** 2)
    x = torch.where(some(0.12), 1 - x, x)
    x = torch.where(some(0.15), x.mean(1, keepdim=True), x)
    x = torch.where(some(0.1), x[:, torch.randperm(3, device=DEVICE)], x)

    # Few pixels, or blur, the same for a quarter of the pictures
    parts = []
    for part in x.chunk(4):
        kind, blur = torch.rand(1).item(), max(0.05, abs(torch.randn(1).item()) * 0.9)
        if kind < 0.2:
            rows = int(torch.randint(17, 34, (1,)))
            part = F.interpolate(part, (rows, rows * 5 // 8), mode="bilinear", antialias=True)
            part = F.interpolate(part, (64, 40), mode="bilinear")
        elif kind > 0.4:
            weights = torch.exp(-(torch.arange(-4.0, 5, device=DEVICE) ** 2) / 2 / blur**2)
            weights = (weights / weights.sum()).expand(3, 1, 1, 9)
            part = F.conv2d(F.pad(part, (0, 0, 4, 4), mode="replicate"), weights.transpose(2, 3), groups=3)
            if torch.rand(1).item() < 0.75:
                part = F.conv2d(F.pad(part, (4, 4, 0, 0), mode="replicate"), weights, groups=3)
        parts.append(part)
    x = torch.cat(parts)
    if torch.rand(1).item() < 0.75:
        x = F.interpolate(x, (HEIGHT, WIDTH), mode="bilinear", antialias=True)
    else:
        x = F.interpolate(x, (HEIGHT, WIDTH), mode="nearest-exact")
    x = (x + torch.randn_like(x) * between(0, 0.05) * contrast).clamp(0, 1)  # Noise
    # The Home Assistant integration always shows the full contrast
    return torch.where(some(0.5), full_contrast(x), x)


def full_contrast(x: torch.Tensor) -> torch.Tensor:
    gray = (x * torch.tensor([0.114, 0.587, 0.299], device=DEVICE)[:, None, None]).sum(1).flatten(1)
    dark, bright = gray.amin(1), gray.quantile(0.9, dim=1)
    return ((x - dark[:, None, None, None]) / (bright - dark).clamp_min(1 / 255)[:, None, None, None]).clamp(0, 1)


def train(pictures: tuple[torch.Tensor, ...], steps: int) -> nn.Sequential:
    *data, often = pictures
    network = build_network().to(DEVICE)
    average = deepcopy(network)  # of the last steps. It is better than the network after any single step
    weights = [value for value in network.parameters() if value.ndim > 1]
    others = [value for value in network.parameters() if value.ndim == 1]
    optimizer = torch.optim.AdamW([{"params": weights, "weight_decay": 0.02}, {"params": others, "weight_decay": 0}])
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, 3e-3, total_steps=steps, pct_start=0.08)
    network.train()
    for step in range(1, steps + 1):
        batch = torch.multinomial(often, BATCH_SIZE, replacement=True)
        moved, answers = move(*(values[batch] for values in data))
        loss = F.cross_entropy(network(photograph(moved)), answers)
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(network.parameters(), 5)
        optimizer.step()
        schedule.step()
        with torch.no_grad():
            for mean, value in zip(average.state_dict().values(), network.state_dict().values(), strict=True):
                if mean.is_floating_point():
                    mean.lerp_(value, 1 - min(0.998, step / (step + 20)))
        if step % 500 == 0:
            print(f"Step {step} of {steps}: loss {loss.item():.3f}", flush=True)
    return average.eval()


def save(network: nn.Sequential, output: Path) -> None:
    """Make every batch norm part of the convolution before it, so there is less to compute."""
    convolutions = [layer for layer in network if isinstance(layer, nn.Conv2d)]
    norms = [layer for layer in network if isinstance(layer, nn.BatchNorm2d)]
    arrays = {}
    for i, (convolution, norm) in enumerate(zip(convolutions, norms, strict=True)):
        assert norm.running_var is not None and norm.running_mean is not None
        scale = norm.weight / torch.sqrt(norm.running_var + norm.eps)
        arrays[f"conv{i}_w"] = convolution.weight * scale[:, None, None, None]
        arrays[f"conv{i}_b"] = norm.bias - norm.running_mean * scale
    linear = network[-1]
    assert isinstance(linear, nn.Linear)
    arrays["fc_w"], arrays["fc_b"] = linear.weight, linear.bias
    np.savez_compressed(output, **{name: array.detach().numpy() for name, array in arrays.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--steps", type=int, default=60000)
    parser.add_argument("--drawn", type=int, default=30000, help="how many digits to draw")
    parser.add_argument("--output", type=Path, default=ROOT / "meter_digits_recognizer" / "model.npz")
    arguments = parser.parse_args()
    torch.manual_seed(1)
    save(train(load_pictures(arguments.drawn), arguments.steps).cpu(), arguments.output)
    print(f"Saved {arguments.output}. Now compare it: uv run evaluate.py")
