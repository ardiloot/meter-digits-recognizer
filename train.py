"""Train the network on images/, and save it for NumPy.

uv run --group train train.py
"""

import argparse
import random
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torchvision.transforms import v2

from meter_digits_recognizer import HEIGHT, NOT_READABLE, WIDTH, prepare

ROOT = Path(__file__).parent
BATCH_SIZE = 32


def build_network() -> nn.Sequential:
    layers: list[nn.Module] = []
    channels = 3
    for i, filters in enumerate((32, 32, 64, 64, 128, 128)):
        layers += [nn.Conv2d(channels, filters, 3, padding=1, bias=False), nn.BatchNorm2d(filters), nn.ReLU()]
        if i % 2:
            layers.append(nn.MaxPool2d(2))
        channels = filters
    pooled = channels * (HEIGHT // 8) * (WIDTH // 8)
    return nn.Sequential(*layers, nn.Flatten(), nn.Dropout(0.4), nn.Linear(pooled, NOT_READABLE + 1))


def _read_bgr(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"))[..., ::-1]


def load_images() -> tuple[torch.Tensor, torch.Tensor]:
    """Return all images and their digits. The folder of an image is its digit."""
    files = sorted((ROOT / "images").glob("*/*.jpg"))
    images = np.stack([prepare(_read_bgr(file)) for file in files])
    digits = torch.tensor([int(file.parent.name) for file in files])
    return torch.from_numpy(images).permute(0, 3, 1, 2), digits


def measure(network: nn.Module, images: torch.Tensor, digits: torch.Tensor) -> tuple[float, float]:
    """Return which share is right, and the loss."""
    network.eval()
    with torch.no_grad():
        scores = network(images)
    return (scores.argmax(1) == digits).float().mean().item(), nn.functional.cross_entropy(scores, digits).item()


def train(epochs: int) -> nn.Sequential:
    images, digits = load_images()
    order = torch.randperm(len(images))
    test, rest = order[: len(order) * 15 // 100], order[len(order) * 15 // 100 :]
    print(f"{len(rest)} images to train, {len(test)} to test")

    change = v2.Compose([v2.ColorJitter(brightness=0.1), v2.RandomAffine(5, translate=(0.1, 0.1), scale=(1.0, 1.2))])
    network = build_network()
    optimizer = torch.optim.Adam(network.parameters())
    best = (-1.0, float("-inf"))
    state = deepcopy(network.state_dict())
    for epoch in range(1, epochs + 1):
        network.train()
        for batch in rest[torch.randperm(len(rest))].split(BATCH_SIZE):
            changed = torch.stack([change(image) for image in images[batch]])
            optimizer.zero_grad()
            nn.functional.cross_entropy(network(changed), digits[batch]).backward()
            optimizer.step()
        right, loss = measure(network, images[test], digits[test])
        if (right, -loss) > best:
            best, state = (right, -loss), deepcopy(network.state_dict())
        print(f"Epoch {epoch}: {right:.1%} of the test images right, best {best[0]:.1%}", flush=True)
    network.load_state_dict(state)
    return network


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
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--output", type=Path, default=ROOT / "meter_digits_recognizer" / "model.npz")
    arguments = parser.parse_args()
    random.seed(1)
    torch.manual_seed(1)
    save(train(arguments.epochs), arguments.output)
    print(f"Saved {arguments.output}")
