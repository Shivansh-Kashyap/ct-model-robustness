"""Train matched clean, blur-augmented and noise-augmented classifiers."""
import argparse
import copy
import hashlib
import json
from pathlib import Path

import run_experiment as base
from run_noise_study import SEEDS as EVALUATION_NOISE_SEEDS, distort
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.optimize import minimize_scalar
import torch
from torch.nn.functional import cross_entropy

ROOT = base.ROOT
OUT = base.OUT / "augmentation_study"
SEEDS = (7, 42, 123)
ARMS = ("clean", "blur", "noise")
CONDITIONS = {"Clean": (0, 0), "Blur σ1": (1, 0), "Blur σ2": (2, 0),
              "Noise SD 15": (0, 15), "Noise SD 30": (0, 30)}


def fingerprints():
    files = (Path(__file__), ROOT / "run_experiment.py", ROOT / "run_noise_study.py",
             ROOT / "organamnist_64.npz", base.OUT / "splits.npz")
    return {file.relative_to(ROOT).as_posix(): base.digest(file) for file in files}


def prepare():
    base.verify_frozen()
    OUT.mkdir(exist_ok=True)
    protocol = {
        "design": "Nine fresh fits. Native 64x64, original 3456 proportional training crops per seed. Three paired seeds and identical initialization and shuffle order across arms.",
        "augmentation": "Clean arm sees original images. Independently for each training presentation, blur and noise arms apply their respective transform with probability 0.5. Blur uses sigma 1 with spatial reflect boundary and truncate 3. Noise adds fresh Gaussian noise with standard deviation 15/255 then clips to [0,1]. Transformation masks use a separate RNG seeded with seed+20000, and noise draws use a CUDA generator seeded with seed+30000.",
        "training": "Adam .001, batch 64, maximum 20 epochs, patience 5 on clean selection log loss. Fit temperatures on the original clean calibration subset.",
        "evaluation": "Primary is paired test macro recall at matching corruptions (blur sigma 1, noise SD 15), with clean recall as the tradeoff. Also report stronger and cross-corruption results and scaled probabilities. Use prior Gaussian corruption definitions and test noise seed. Exploratory follow-up on previously evaluated images.",
        "conditions": CONDITIONS,
        "sha256": fingerprints(),
    }
    with (OUT / "protocol.json").open("x", encoding="utf-8") as file:
        json.dump(protocol, file, indent=2)


def blur(images, sigma):
    return gaussian_filter(images, sigma=(0, 0, sigma, sigma), mode="reflect", truncate=3.)


def train():
    torch.set_num_threads(6)
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    device = torch.device("cuda")
    train_images, train_labels = base.load_images("native64", "train", torch.device("cpu"))
    val_images, val_labels = base.load_images("native64", "val", device)
    with np.load(base.OUT / "splits.npz") as splits:
        selection, calibration = splits["selection"], splits["calibration"]
        subsets = {seed: splits[f"s{seed}_b10"] for seed in SEEDS}
    for seed, indices in subsets.items():
        assert len(np.unique(indices)) == 3456
        clean = train_images[indices]
        blurred = torch.from_numpy(blur(clean.numpy(), 1)).to(device)
        clean = clean.to(device)
        targets = torch.tensor(train_labels[indices], device=device, dtype=torch.long)
        reference = json.loads((base.OUT / f"native64_b10_s{seed}" / "result.json").read_text())
        for arm in ARMS:
            folder = OUT / f"{arm}_{seed}"
            folder.mkdir(exist_ok=True)
            if (folder / "training.json").exists():
                continue
            torch.manual_seed(seed)
            net = base.model().to(device)
            initial_hash = hashlib.sha256(b"".join(t.cpu().numpy().tobytes() for t in net.state_dict().values())).hexdigest()
            assert initial_hash == reference["initial_weights_sha256"]
            optimizer = torch.optim.Adam(net.parameters(), lr=.001)
            shuffle = torch.Generator().manual_seed(seed + 10000)
            masks = np.random.default_rng(seed + 20000)
            noise_rng = torch.Generator(device=device).manual_seed(seed + 30000)
            best_loss = float("inf")
            history = []
            changed = 0
            for epoch in range(1, 21):
                net.train()
                for batch in torch.randperm(len(indices), generator=shuffle).split(64):
                    x = clean[batch]
                    if arm != "clean":
                        chosen = (masks.random(len(batch)) < .5)
                        changed += int(chosen.sum())
                        mask = torch.from_numpy(chosen).to(device).view(-1, 1, 1, 1)
                        if arm == "blur":
                            transformed = blurred[batch]
                        else:
                            noise = torch.randn(x.shape, device=device, generator=noise_rng)
                            transformed = (x + (15 / 255) * noise).clamp(0, 1)
                        x = torch.where(mask, transformed, x)
                    optimizer.zero_grad(set_to_none=True)
                    cross_entropy(net(x), targets[batch]).backward()
                    optimizer.step()
                score = base.nll(base.predict(net, val_images[selection]), val_labels[selection])
                assert np.isfinite(score)
                history.append(score)
                if score < best_loss:
                    best_loss, best_epoch = score, epoch
                    weights = copy.deepcopy(net.state_dict())
                if epoch - best_epoch >= 5:
                    break
            net.load_state_dict(weights)
            logits = base.predict(net, val_images[calibration])
            labels = val_labels[calibration]
            fit = minimize_scalar(lambda t: base.nll(logits, labels, np.exp(t)), bounds=(-4, 4), method="bounded")
            assert fit.success and fit.fun <= base.nll(logits, labels) + 1e-6
            torch.save({k: v.cpu() for k, v in weights.items()}, folder / "weights.pt")
            base.write_json(folder / "training.json", dict(seed=seed, arm=arm, best_epoch=best_epoch,
                selection_loss=history, temperature=float(np.exp(fit.x)), initial_weights_sha256=initial_hash,
                augmented_fraction=changed / (len(history) * len(indices)),
                checkpoint_sha256=base.digest(folder / "weights.pt")))
            print(f"{arm} seed {seed}: selected epoch {best_epoch} of {len(history)}", flush=True)


def test():
    destination = OUT / "test_results.json"
    if destination.exists():
        raise FileExistsError(destination)
    folders = [OUT / f"{arm}_{seed}" for seed in SEEDS for arm in ARMS]
    runs = [json.loads((folder / "training.json").read_text()) for folder in folders]
    for folder, run in zip(folders, runs):
        assert base.digest(folder / "weights.pt") == run["checkpoint_sha256"]
        fraction = run["augmented_fraction"]
        assert (fraction == 0 if run["arm"] == "clean" else .48 < fraction < .52)
    clean, labels = base.load_images("native64", "test", torch.device("cpu"))
    source = clean.numpy()
    noise = np.random.default_rng(EVALUATION_NOISE_SEEDS["test"]).standard_normal(source.shape, dtype=np.float32)
    device = torch.device("cuda")
    results = []
    for condition_id, (name, (sigma, sd)) in enumerate(CONDITIONS.items()):
        pixels = blur(source, sigma) if sigma else distort(source, noise, sd)
        inputs = torch.from_numpy(pixels).to(device)
        for folder, run in zip(folders, runs):
            net = base.model().to(device)
            net.load_state_dict(torch.load(folder / "weights.pt", map_location=device, weights_only=True))
            logits = base.predict(net, inputs)
            assert logits.shape == (17778, 11) and np.isfinite(logits).all()
            raw = base.metrics(logits, labels)
            scaled = base.metrics(logits, labels, run["temperature"])
            hits = labels == logits.argmax(1)
            recall = np.bincount(labels[hits], minlength=11) / np.bincount(labels, minlength=11)
            assert np.allclose(recall, raw["per_class_recall"]) and np.isclose(recall.mean(), raw["macro_recall"])
            assert raw["accuracy"] == scaled["accuracy"]
            np.savez_compressed(folder / f"test_condition_{condition_id}.npz", logits=logits, labels=labels)
            results.append(dict(**run, condition=name, raw=raw, scaled=scaled))
        del inputs
        print(f"Test {name} complete for all 9 models", flush=True)
    assert len(results) == 45
    base.write_json(destination, results)


def summarize():
    records = json.loads((OUT / "test_results.json").read_text())
    lookup = {(r["arm"], r["seed"], r["condition"]): r for r in records}
    assert len(lookup) == 45

    def values(arm, condition, kind, metric):
        return np.array([lookup[arm, seed, condition][kind][metric] for seed in SEEDS])

    lines = ["# Training augmentation results", "",
             "All nine fits used the same 3,456 native 64×64 crops within each seed. The augmented arms transformed roughly half of training image presentations, using Gaussian blur at σ1 pixel or Gaussian noise at SD 15 on the 0–255 scale. The test corruption was identical for all models within a condition.", "",
             "| Test condition | Clean training | Blur training | Noise training |",
             "|---|---:|---:|---:|"]
    for condition in CONDITIONS:
        scores = [values(arm, condition, "raw", "macro_recall").mean() for arm in ARMS]
        lines.append("|" + condition + "|" + "|".join(f"{score:.2%}" for score in scores) + "|")
    lines += ["", "## Paired macro recall changes versus clean training", "",
              "| Training arm | Test condition | Seed 7 (pp) | Seed 42 (pp) | Seed 123 (pp) | Mean (pp) |",
              "|---|---|---:|---:|---:|---:|"]
    for arm in ARMS[1:]:
        for condition in CONDITIONS:
            delta = 100 * (values(arm, condition, "raw", "macro_recall") - values("clean", condition, "raw", "macro_recall"))
            lines.append(f"|{arm}|{condition}|" + "|".join(f"{v:+.2f}" for v in [*delta, delta.mean()]) + "|")
    lines += ["", "## Probability quality after temperature scaling", "",
              "| Training arm | Test condition | Log loss | ECE | Wrong / all predictions with confidence ≥90% |",
              "|---|---|---:|---:|---:|"]
    for arm in ARMS:
        for condition in CONDITIONS:
            nll, ece, wrong, count = [values(arm, condition, "scaled", metric).mean() for metric in
                                      ("nll", "ece15", "high_confidence_errors", "high_confidence_count")]
            lines.append(f"|{arm}|{condition}|{nll:.4f}|{ece:.4f}|{wrong:.1f} / {count:.1f}|")
    lines += ["", "Results average three training seeds that share test images. Temperatures and checkpoints were chosen on separate clean validation subsets. The follow-up uses the previously analyzed OrganAMNIST test images, one fixed noise realization and simulated pixel changes. Stronger and cross-corruption results are exploratory.", "",
              "![Test macro recall by training augmentation and evaluation condition](augmentation_recall.png)"]
    fig, ax = plt.subplots(figsize=(10, 4.8), layout="constrained")
    x = np.arange(len(CONDITIONS))
    for offset, arm, color in zip((-.24, 0, .24), ARMS, ("#575757", "#a64b13", "#126b84")):
        scores = [100 * values(arm, c, "raw", "macro_recall").mean() for c in CONDITIONS]
        ax.bar(x + offset, scores, width=.22, color=color, label=f"{arm.capitalize()} training")
    ax.set(xticks=x, xticklabels=list(CONDITIONS), ylabel="Test macro recall (%)", ylim=(0, 100))
    ax.legend()
    ax.grid(axis="y", alpha=.2)
    ax.set_axisbelow(True)
    fig.savefig(OUT / "augmentation_recall.png", dpi=170)
    plt.close(fig)
    (OUT / "Augmentation Results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["prepare", "train", "test", "summarize"])
    mode = parser.parse_args().mode
    if mode in ("train", "test"):
        assert json.loads((OUT / "protocol.json").read_text())["sha256"] == fingerprints()
    {"prepare": prepare, "train": train, "test": test, "summarize": summarize}[mode]()
