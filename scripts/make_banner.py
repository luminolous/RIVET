"""Render the animation at the top of the README from scenes that were recorded in a test, without a window.

It uses the same scenes as the demo video, without the failure, which the results page shows. Needs the extras `plot`,
`train` and `video`.
Run from any folder:
python scripts/make_banner.py [--out docs/images/banner.gif]
"""

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from make_video import CLIPS, FRAME_S, REFUSAL, REFUSED, SIZE, Stage, numbered, recorded_index
from record_dataset import REPOSITORY

FPS = 10
WIDTH = 800
SPEEDS = {"fetch": 2, "sort": 4, "tidy": 8}
READ_S, END_S, REFUSED_S = 1.2, 0.8, 2.5


def pictures():
    """All pictures with the time each one is shown, in seconds."""
    for place, clip in enumerate(CLIPS):
        with Stage(clip) as stage:
            sentence, told = stage.row["sentence"], stage.row["told"]
            speed, count = SPEEDS[clip.task], len(stage.frames)
            about = {"speed": speed, "source": "Picked test scene", "label": numbered(place)}
            yield stage.picture(0, sentence, **about), READ_S / 2
            yield stage.picture(0, sentence, told, **about), READ_S / 2
            for number in range(round((count - 1) * FRAME_S / speed * FPS)):
                yield stage.picture(recorded_index(number / FPS, speed, count), sentence, told, **about), 1 / FPS
            yield stage.picture(count - 1, sentence, told, end=clip.end, **about), END_S
    with Stage(CLIPS[-1]) as stage:
        about = {"source": "Picked test sentence", "label": numbered(len(CLIPS))}
        yield stage.picture(0, REFUSED, refusal=REFUSAL, **about), REFUSED_S


def shared_palette(images):
    """One palette for all pictures, so colours do not flicker.

    Half of it follows the area of each colour. The other half takes each colour once, or small bright things such as
    the handles of the pliers would get the colour of something larger.
    """
    pixels = np.concatenate([np.asarray(image)[::3, ::3].reshape(-1, 3) for image in images[:: len(images) // 24]])
    once = np.unique(pixels // 12 * 12 + 6, axis=0).astype(np.uint8)
    colors = []
    for sample in (pixels, once):
        colors += Image.fromarray(sample[None]).quantize(128, kmeans=3).getpalette()[: 3 * 128]
    palette = Image.new("P", (1, 1))
    palette.putpalette(colors)
    return palette


def main():
    parser = argparse.ArgumentParser(description="Render the animation of the README")
    parser.add_argument("--out", type=Path, default=REPOSITORY / "docs" / "images" / "banner.gif")
    args = parser.parse_args()
    size = (WIDTH, round(WIDTH * SIZE[1] / SIZE[0]))
    images, times_ms = [], []
    for image, time_s in pictures():
        images.append(image.resize(size, Image.Resampling.LANCZOS))
        times_ms.append(round(1000 * time_s))
    palette = shared_palette(images)
    images = [image.quantize(palette=palette, dither=Image.Dither.NONE) for image in images]
    images[0].save(args.out, save_all=True, append_images=images[1:], duration=times_ms, loop=0, optimize=False)
    print(f"wrote {args.out}: {sum(times_ms) / 1000:.1f} s, {args.out.stat().st_size / 1e6:.1f} MB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
