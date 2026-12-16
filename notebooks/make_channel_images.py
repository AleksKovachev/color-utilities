"""Makes the RGB channel images of the initial research notebook.

The original image is 9 stripes of color. The other images show what each RGB channel, or pair of
channels, keeps of it. The script saves the images as PNG files, embeds them in the notebook as
attachments of the Markdown cells that refer to them, or both.

Usage, from the repository root:
    python notebooks/make_channel_images.py --output <directory>
    python notebooks/make_channel_images.py --embed

Close the notebook in the editor before embedding, so the editor doesn't save over the new attachments.
"""

import argparse
import base64
import io
import json
import re
from pathlib import Path

import numpy as np
from PIL import Image

NOTEBOOK_PATH = Path(__file__).with_name("initial_research.ipynb")

# Every image is IMAGE_HEIGHT pixels high and 9 stripes of STRIPE_WIDTH pixels wide
STRIPE_WIDTH = 45
IMAGE_HEIGHT = 405

# The stripes of the original image, from left to right
STRIPE_COLORS = (
    (255, 0, 0),      # Red
    (0, 0, 255),      # Blue
    (0, 255, 0),      # Green
    (255, 0, 255),    # Magenta
    (255, 255, 0),    # Yellow
    (0, 255, 255),    # Cyan
    (0, 0, 0),        # Black
    (126, 60, 183),   # Purple
    (255, 255, 255),  # White
)

CHANNEL_INDICES = {"R": 0, "G": 1, "B": 2}

# The color images by name, with the channels each keeps. The other channels are 0.
COLOR_IMAGES = {
    "RGB_Channels_R": "R",
    "RGB_Channels_G": "G",
    "RGB_Channels_B": "B",
    "RGB_Channels_RG": "RG",
    "RGB_Channels_RB": "RB",
    "RGB_Channels_GB": "GB",
    "RGB_Channels_All": "RGB",
}

# The grayscale images by name, with the channel each shows as gray levels
GRAYSCALE_IMAGES = {
    "RGB_Channels_BW_R": "R",
    "RGB_Channels_BW_G": "G",
    "RGB_Channels_BW_B": "B",
}

# A reference to an attachment in a Markdown cell, as in ![Red channel](attachment:RGB_Channels_R.png)
ATTACHMENT_PATTERN = re.compile(r"attachment:([^\s)\"']+)")


def make_original_image():
    """Returns the original image, the stripes side by side, as an array of shape (height, width, 3)."""
    stripe_row = np.repeat(np.array(STRIPE_COLORS, dtype=np.uint8), STRIPE_WIDTH, axis=0)
    return np.tile(stripe_row, (IMAGE_HEIGHT, 1, 1))


def get_png_bytes(pixels):
    """Returns an image array encoded as a PNG file."""
    buffer = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(pixels)).save(buffer, format="PNG", optimize=True)
    return buffer.getvalue()


def make_images():
    """Returns every image as PNG bytes, by file name."""
    original = make_original_image()
    images = {}

    for name, channels in COLOR_IMAGES.items():
        pixels = np.zeros_like(original)
        for channel in channels:
            index = CHANNEL_INDICES[channel]
            pixels[..., index] = original[..., index]
        images[f"{name}.png"] = get_png_bytes(pixels)

    for name, channel in GRAYSCALE_IMAGES.items():
        images[f"{name}.png"] = get_png_bytes(original[..., CHANNEL_INDICES[channel]])

    return images


def save_images(images, directory):
    """Saves the images as PNG files in the directory."""
    directory.mkdir(parents=True, exist_ok=True)
    for file_name, png_bytes in images.items():
        (directory / file_name).write_bytes(png_bytes)
    print(f"Saved {len(images)} images in {directory}")


def embed_images(images, notebook_path):
    """Embeds the images in the notebook, in every Markdown cell that refers to them."""
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    embedded_names = set()

    for cell in notebook["cells"]:
        if cell["cell_type"] != "markdown":
            continue
        referenced_names = set(ATTACHMENT_PATTERN.findall("".join(cell["source"]))) & images.keys()
        if not referenced_names:
            continue
        attachments = cell.setdefault("attachments", {})
        for file_name in sorted(referenced_names):
            attachments[file_name] = {"image/png": base64.b64encode(images[file_name]).decode("ascii")}
        embedded_names |= referenced_names

    if not embedded_names:
        raise SystemExit(f"No Markdown cell in {notebook_path} refers to the images")

    # The same layout as the notebook editor writes, so a run with unchanged images changes no byte
    notebook_text = json.dumps(notebook, indent=1, ensure_ascii=False, sort_keys=True) + "\n"
    notebook_path.write_text(notebook_text, encoding="utf-8", newline="\n")
    print(f"Embedded {len(embedded_names)} images in {notebook_path}")

    for file_name in sorted(images.keys() - embedded_names):
        print(f"No Markdown cell refers to {file_name}")


def main():
    """Makes the images and saves them, embeds them, or both, as the arguments say."""
    parser = argparse.ArgumentParser(description="Makes the RGB channel images of the initial research notebook.")
    parser.add_argument("--output", type=Path, help="the directory to save the images in, as PNG files")
    parser.add_argument("--embed", action="store_true", help=f"embeds the images in {NOTEBOOK_PATH.name}")
    arguments = parser.parse_args()

    if arguments.output is None and not arguments.embed:
        parser.error("give --output, --embed or both")

    images = make_images()
    if arguments.output is not None:
        save_images(images, arguments.output)
    if arguments.embed:
        embed_images(images, NOTEBOOK_PATH)


if __name__ == "__main__":
    main()
