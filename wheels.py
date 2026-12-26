"""Draw digits of meters that do not exist, to train the network for meters it has never seen.

Without them, it reads about 2% fewer digits of such meters.
"""

from functools import cache
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageFilter

type Floats = NDArray[np.floating]
type Picture = NDArray[np.uint8]
# A picture, its digit, how much lower than the middle the digit is, and how far away the next one is (1 = a whole box)
type Drawn = tuple[Picture, int, float, float]

NO_DIGIT = 10
WIDTH, HEIGHT = 64, 128  # of a picture. The digit is in the 40x64 pixels in its middle
FINE = 2  # Everything is drawn larger first
W, H = WIDTH * FINE, HEIGHT * FINE
BOX_W, BOX_H = 40 * FINE, 64 * FINE
Y, X = np.mgrid[:H, :W].astype(np.float32) - np.array([H / 2, W / 2], dtype=np.float32)[:, None, None]
GLYPHS = Path(__file__).parent / "images" / "glyphs.png"  # A row for each typeface
GLYPH_W, GLYPH_H = 48, 64


@cache
def _typefaces() -> list[list[Image.Image]]:
    sheet = Image.open(GLYPHS).convert("L")
    rows = []
    for top in range(0, sheet.height, GLYPH_H):
        cells = [sheet.crop((left, top, left + GLYPH_W, top + GLYPH_H)) for left in range(0, sheet.width, GLYPH_W)]
        rows.append([cell.crop((box[0], 0, box[2], GLYPH_H)) for cell in cells if (box := cell.getbbox())])
    return rows


def _glyph(image: Image.Image, width: float, height: float) -> Image.Image:
    return image.resize((max(2, round(width)), max(2, round(height))), Image.Resampling.BICUBIC)


def _color(rng: np.random.Generator, dark: bool) -> Floats:
    light = rng.uniform(0.02, 0.3) if dark else rng.uniform(0.62, 1)
    return np.clip(light * (1 + rng.normal(0, 0.06, 3)), 0, 1)


def _red(rng: np.random.Generator) -> Floats:
    return np.array([rng.uniform(0.45, 0.95), *rng.uniform(0.02, 0.25, 2)])


def _share(image: Image.Image) -> Floats:
    return np.asarray(image, dtype=np.float32)[..., None] / np.float32(255)


def _wheel(rng: np.random.Generator, size: float = 1) -> Drawn:
    """A wheel behind its window. It can stand between two digits."""
    faces = _typefaces()
    face = faces[rng.integers(len(faces))]
    digit = int(rng.integers(10))
    height = size * BOX_H / 1.16 * (rng.uniform(0.86, 1.08) if rng.random() < 0.8 else rng.uniform(0.62, 0.86))
    pitch = height * rng.uniform(1.02, 1.6)
    narrow = height / GLYPH_H * rng.uniform(0.75, 1.15)
    widest = BOX_W * 0.98 * max(1, size)
    digits = [_glyph(image, np.clip(image.width * narrow, 6, widest), height) for image in face]
    if bold := int(rng.integers(3)):
        digits = [image.filter(ImageFilter.MaxFilter(2 * bold + 1)) for image in digits]
    lower = pitch * (rng.normal(0, 0.06) if rng.random() < 0.6 else rng.uniform(-0.5, 0.5))

    dark = bool(rng.random() < 0.55)
    ink, ground = _color(rng, not dark), _color(rng, dark)
    colors = rng.random()
    if colors < 0.12:
        ink, ground = _color(rng, bool(rng.random() < 0.1)), _red(rng)
    elif colors < 0.27:
        ink, ground = _red(rng), _color(rng, False)

    def turned(middle: float, offset: float, first: int) -> Floats:
        """The wheel with the digit `first`, and those before and after it."""
        layer = Image.new("L", (W, H))
        for step in range(-2, 3):
            image = digits[(first + step) % 10]
            layer.paste(image, (round(middle - image.width / 2), round(H / 2 + offset + step * pitch - height / 2)))
        return _share(layer)

    share = turned(W / 2 + rng.normal(0, 0.02) * BOX_W, lower, digit)
    if rng.random() < 0.5:  # It is round, so what turns away from the camera looks lower
        radius = pitch * rng.uniform(1.1, 2.2)
        rows = np.rint(np.arcsin(np.clip(Y[:, 0] / radius, -0.999, 0.999)) * radius + H / 2).astype(int)
        share = np.where(((rows >= 0) & (rows < H))[:, None, None], share[rows.clip(0, H - 1)], 0)
    picture = ground * (1 - share) + ink * share
    picture *= (1 - rng.uniform(0, 0.5) * np.abs(Y / (H / 2)) ** 2)[..., None]  # A wheel is darker at its edges

    if rng.random() < 0.88:  # The window
        # Sometimes it is hardly wider than the digit, or hides a part of it
        width = BOX_W * rng.uniform(0.8, 1.35) if rng.random() < 0.8 else digits[digit].width * rng.uniform(1.2, 1.7)
        tall = min(H * 0.98, height * (rng.uniform(1, 1.9) if rng.random() < 0.6 else rng.uniform(0.7, 1.1)))
        x, y = X - rng.normal(0, 0.03) * BOX_W, Y - rng.normal(0, 0.08) * BOX_H
        inside = (np.abs(x) < width / 2) & (np.abs(y) < tall / 2)
        soft = _share(
            Image.fromarray(inside.astype(np.uint8) * 255).filter(ImageFilter.GaussianBlur(rng.uniform(1, 5)))
        )
        shadow = np.clip((rng.uniform(0.05, 0.3) - 0.5 - y / tall) / 0.2, 0, 1) * rng.uniform(0, 0.7)
        frame = _color(rng, bool(rng.random() < (0.65 if dark else 0.25)))
        picture = picture * (1 - shadow[..., None]) * soft + frame * (1 - soft)
        if rng.random() < 0.35:
            sides, ends = np.abs(np.abs(x) - width / 2), np.abs(np.abs(y) - tall / 2)
            picture[(sides < rng.uniform(1, 4)) | (ends < rng.uniform(1, 4))] = _color(rng, bool(rng.random() < 0.5))
        if rng.random() < 0.3:  # Teeth, or the scale next to the last digit
            tooth, side = rng.uniform(4, 9) * FINE, rng.choice([-1, 1])
            teeth = ((Y + lower) % tooth < tooth / 2) & (np.abs(x - side * width * 0.46) < width * 0.06) & inside
            picture[teeth] = ink if rng.random() < 0.5 else _color(rng, not dark)
    if rng.random() < 0.4:  # The wheels next to it, sometimes very close
        near, post = rng.uniform(0.62, 1.4), _color(rng, bool(rng.random() < 0.5))
        edge = BOX_W * (near / 2 if near < 1 else 0.52)
        for side in (-1, 1):
            if rng.random() < 0.8:
                offset = pitch * (0 if rng.random() < 0.7 else rng.uniform(-0.5, 0.5))
                share = turned(W / 2 + side * BOX_W * near, offset, int(rng.integers(10)))
                picture = np.where((side * X > edge)[..., None], ground * (1 - share) + ink * share, picture)
                if rng.random() < 0.6:
                    picture[np.abs(side * X - edge) < rng.uniform(1, BOX_W * 0.06)] = post
    if rng.random() < 0.15:  # A reflection
        far = (Y - rng.uniform(-0.5, 0.5) * BOX_H) / (BOX_H * rng.uniform(0.04, 0.2))
        light = np.exp(-(far**2))[..., None] * rng.uniform(0.3, 1)
        picture = picture * (1 - light) + rng.uniform(0.7, 1) * light
    if rng.random() < 0.06:  # One side is hidden
        picture[rng.choice([-1, 1]) * X > BOX_W * rng.uniform(0.12, 0.3)] = _color(rng, bool(rng.random() < 0.5))

    if abs(lower) > pitch / 2:
        digit, lower = (digit - int(np.sign(lower))) % 10, lower - np.sign(lower) * pitch
    image = Image.fromarray((np.clip(picture, 0, 1) * 255).astype(np.uint8))
    image = image.rotate(rng.normal(0, 1.5), Image.Resampling.BILINEAR, fillcolor=image.getpixel((2, 2)))
    image = image.resize((WIDTH, HEIGHT), Image.Resampling.BOX)
    return np.asarray(image), digit, float(lower / BOX_H), float(pitch / BOX_H)


def draw(seed: int) -> Drawn:
    rng = np.random.default_rng(seed)
    if rng.random() < 0.05:  # Not one digit, because the box is much too large or too small
        size = rng.uniform(0.25, 0.42) if rng.random() < 0.6 else rng.uniform(1.8, 2.6)
        return _wheel(rng, size)[0], NO_DIGIT, 0, np.inf
    return _wheel(rng)


def draw_many(count: int) -> tuple[Picture, NDArray[np.intp], Floats, Floats]:
    with Pool() as pool:
        pictures, digits, places, distances = zip(*pool.imap(draw, range(count), chunksize=64), strict=True)
    return np.stack(pictures), np.array(digits), np.array(places), np.array(distances)
