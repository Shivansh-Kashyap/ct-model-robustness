"""Compare saved classifiers on identical images with controlled detail loss."""
import argparse
import json
from pathlib import Path

from run_intensity_study import ARMS, BUDGETS, LABELS, ROOT, base, frozen_inputs
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import softmax
import torch
from torch.nn.functional import interpolate

OUT = base.OUT / "downsampling_study"
SIZES = (64, 48, 32, 16)


def resize(images, size):
    if size == 64:
        return images
    smaller = interpolate(images, size=(size, size), mode="bilinear",
                          align_corners=False, antialias=True)
    return interpolate(smaller, size=(64, 64), mode="bilinear", align_corners=False)


def fingerprints():
    return {**frozen_inputs(), Path(__file__).name: base.digest(Path(__file__))}


def prepare():
    base.verify_frozen()
    OUT.mkdir(exist_ok=True)
    protocol = {
        "intermediate_image_sizes": SIZES,
        "source": "Official native 64x64 crops for both model groups",
        "transform": "Antialiased bilinear downsampling followed by bilinear enlargement to 64x64. align_corners=False. At 64, use the source directly.",
        "design": "All 18 original checkpoints. Identical transformed tensors across models. Keep original fitted temperatures. Evaluate validation first.",
        "primary": "Test macro recall at each size and budget, averaged over three training seeds.",
        "scope": "Exploratory follow-up on previously evaluated images. The enlarged28 models receive a different representation from their original evaluation.",
        "sha256": fingerprints(),
    }
    with (OUT / "protocol.json").open("x", encoding="utf-8") as file:
        json.dump(protocol, file, indent=2)
    with np.load(ROOT / "organamnist_64.npz") as data:
        labels = data["val_labels"].ravel()
        indices = [np.flatnonzero(labels == c)[0] for c in (4, 10, 6, 7)]
        images = torch.from_numpy(data["val_images"][indices, None]).float() / 255
    fig, axes = plt.subplots(4, 4, figsize=(8, 8), layout="constrained")
    for col, size in enumerate(SIZES):
        for row, image in enumerate(resize(images, size)):
            ax = axes[row, col]
            ax.imshow(image[0], cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            ax.set_title(f"{LABELS[labels[indices[row]]]}\n{size}×{size} source grid")
            ax.axis("off")
    fig.savefig(OUT / "validation_preview.png", dpi=150)
    plt.close(fig)


def evaluate(split):
    protocol = json.loads((OUT / "protocol.json").read_text(encoding="utf-8"))
    assert protocol["sha256"] == fingerprints()
    destination = OUT / f"{split}_results.json"
    if destination.exists():
        raise FileExistsError(destination)
    if split == "test" and not (OUT / "val_results.json").exists():
        raise RuntimeError("Run validation before test")
    torch.set_num_threads(6)
    device = torch.device("cuda")
    clean, labels = base.load_images("native64", split, torch.device("cpu"))
    metadata = [json.loads(p.read_text()) for p in sorted(base.OUT.glob("*/result.json"))]
    logits_archive = {"labels": labels}
    results = []
    for size in SIZES:
        transformed = resize(clean, size)
        assert transformed.shape == clean.shape
        assert torch.isfinite(transformed).all() and transformed.min() >= 0 and transformed.max() <= 1.000001
        inputs = transformed.to(device)
        for run in metadata:
            folder = base.OUT / run["run"]
            model = base.model().to(device)
            model.load_state_dict(torch.load(folder / "weights.pt", map_location=device, weights_only=True))
            logits = base.predict(model, inputs)
            assert np.isfinite(logits).all()
            if size == 64 and run["arm"] == "native64":
                name = "test_predictions.npz" if split == "test" else "validation_predictions.npz"
                with np.load(folder / name) as original:
                    assert np.array_equal(labels, original["labels"])
                    assert np.max(np.abs(logits - original["logits"])) < .001
            raw = base.metrics(logits, labels)
            scaled = base.metrics(logits, labels, run["temperature"])
            right = logits.argmax(1) == labels
            recall = np.bincount(labels[right], minlength=11) / np.bincount(labels, minlength=11)
            assert np.allclose(recall, raw["per_class_recall"])
            for temperature, metrics in ((1., raw), (run["temperature"], scaled)):
                scores = logits / temperature
                nll = (np.logaddexp.reduce(scores, axis=1) - scores[np.arange(len(labels)), labels]).mean()
                high = softmax(scores, axis=1).max(1) >= .9
                assert np.isclose(nll, metrics["nll"], atol=1e-9)
                assert int(high.sum()) == metrics["high_confidence_count"]
                assert int((high & ~right).sum()) == metrics["high_confidence_errors"]
            key = f'{run["run"]}_size{size}'
            logits_archive[key] = logits
            results.append(dict(run=run["run"], arm=run["arm"], budget=run["budget"], seed=run["seed"],
                                size=size, raw=raw, scaled=scaled, logits_key=key))
        del inputs, transformed
        print(f"{split} size {size} complete for 18 checkpoints", flush=True)
    assert len(results) == 72
    np.savez_compressed(OUT / f"{split}_predictions.npz", **logits_archive)
    base.write_json(destination, results)


def summarize():
    results = json.loads((OUT / "test_results.json").read_text(encoding="utf-8"))
    originals = json.loads((base.OUT / "test_results.json").read_text(encoding="utf-8"))

    def mean(arm, budget, size, metric="macro_recall", kind="raw"):
        values = [r[kind][metric] for r in results if (r["arm"], r["budget"], r["size"]) == (arm, budget, size)]
        assert len(values) == 3
        return np.mean(values, axis=0)

    lines = ["# Controlled downsampling results", "",
             "Both model groups received identical native CT crops. We reduced each 64×64 crop to 48×48, 32×32 or 16×16 with antialiased bilinear resizing, then enlarged it to 64×64. The clean common input was the original native 64×64 crop.", "",
             "| Training data | Intermediate size | Enlarged 28×28 trained recall | Native 64×64 trained recall | Native minus enlarged (pp) |",
             "|---|---:|---:|---:|---:|"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=True, layout="constrained")
    for ax, budget in zip(axes, BUDGETS):
        for (arm, label), color in zip(ARMS.items(), ("#a64b13", "#126b84")):
            ax.plot(SIZES, [100 * mean(arm, budget, size) for size in SIZES], "-o", color=color, label=f"{label} trained")
        ax.set(title=f"{budget:.0%} training data", xlabel="Intermediate width (pixels)", xticks=SIZES)
        ax.invert_xaxis()
        ax.grid(alpha=.25)
        for size in SIZES:
            a, b = [100 * mean(arm, budget, size) for arm in ARMS]
            lines.append(f"|{budget:.0%}|{size}|{a:.2f}%|{b:.2f}%|{b-a:+.2f}|")
    axes[0].set_ylabel("Test macro recall (%)")
    axes[0].legend(fontsize=8)
    fig.savefig(OUT / "downsampling_recall.png", dpi=170)
    plt.close(fig)
    lines += ["", "## Original versus common clean input", "",
              "| Training data | Enlarged 28×28 trained on usual enlarged inputs | Same models on native 64×64 inputs |",
              "|---|---:|---:|"]
    for budget in BUDGETS:
        usual = np.mean([r["raw"]["macro_recall"] for r in originals if r["arm"] == "resized28" and r["budget"] == budget])
        lines.append(f"|{budget:.0%}|{usual:.2%}|{mean('resized28', budget, 64):.2%}|")
    lines += ["", "## Confidence with all training data", "",
              "| Model training representation | Intermediate size | Scaled log loss | Scaled ECE | Wrong / all predictions with confidence ≥90% |",
              "|---|---:|---:|---:|---:|"]
    for arm, label in ARMS.items():
        for size in SIZES:
            loss, ece, wrong, count = [mean(arm, 1., size, metric, "scaled") for metric in
                                      ("nll", "ece15", "high_confidence_errors", "high_confidence_count")]
            lines.append(f"|{label}|{size}|{loss:.4f}|{ece:.4f}|{wrong:.1f} / {count:.1f}|")
    lines += ["", "The table reports means over three training seeds. The temperatures come from the original validation procedure. Per-organ recall and confusion matrices are in the result JSON.", "",
              "The simulated resizing changes detail and how the input matches the training distribution. The common-input 64×64 baseline has a representation shift for models trained on enlarged 28×28 crops. This comparison concerns processed OrganAMNIST images and the fixed interpolation method.", "",
              "![Validation image preview](validation_preview.png)", "", "![Test recall curves](downsampling_recall.png)"]
    (OUT / "Downsampling Results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["prepare", "val", "test", "summarize"])
    mode = parser.parse_args().mode
    if mode == "prepare":
        prepare()
    elif mode == "summarize":
        summarize()
    else:
        evaluate(mode)
