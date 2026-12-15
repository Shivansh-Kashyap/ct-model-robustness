"""Display OrganAMNIST training images without touching model/test results."""

import argparse
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".matplotlib"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


LABELS = [
    "bladder", "left femur", "right femur", "heart", "left kidney",
    "right kidney", "liver", "left lung", "right lung", "pancreas", "spleen",
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--class-id", type=int, choices=range(11), help="Show one class (0–10)")
    parser.add_argument("--index", type=int, default=0, help="Index within that class, starting at 0")
    args = parser.parse_args()

    with np.load(ROOT / "organamnist.npz") as dataset:
        images = dataset["train_images"]
        labels = dataset["train_labels"].reshape(-1)

    if args.class_id is None:
        # Fixed first four examples in archive order: reproducible, no visual cherry-picking.
        fig, axes = plt.subplots(11, 4, figsize=(10, 18), constrained_layout=True)
        for class_id, name in enumerate(LABELS):
            indices = np.flatnonzero(labels == class_id)[:4]
            for column, image_index in enumerate(indices):
                ax = axes[class_id, column]
                ax.imshow(images[image_index], cmap="gray", vmin=0, vmax=255,
                          interpolation="nearest")
                ax.set_xticks([])
                ax.set_yticks([])
                if column == 0:
                    ax.set_ylabel(f"{class_id}: {name}\n(n={len(np.flatnonzero(labels == class_id))})",
                                  rotation=0, ha="right", va="center", labelpad=15)
        fig.suptitle("OrganAMNIST: first four training examples per organ (28 × 28 pixels)",
                     fontsize=14)
        output = ROOT / "dataset_contact_sheet.png"
    else:
        indices = np.flatnonzero(labels == args.class_id)
        if args.index < 0 or args.index >= len(indices):
            parser.error(f"--index must be between 0 and {len(indices) - 1} for class {args.class_id}")
        image_index = indices[args.index]
        fig, ax = plt.subplots(figsize=(6, 6), constrained_layout=True)
        ax.imshow(images[image_index], cmap="gray", vmin=0, vmax=255,
                  interpolation="nearest")
        ax.set_title(f"Training image {image_index} | class {args.class_id}: {LABELS[args.class_id]}")
        ax.set_xlabel("Pixel column")
        ax.set_ylabel("Pixel row")
        output = ROOT / f"training_class_{args.class_id}_index_{args.index}.png"

    fig.savefig(output, dpi=160, facecolor="white")
    plt.close(fig)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
