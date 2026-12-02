"""Download the two Kaggle datasets, list their images and pick the few-shot examples.

Run once with `python data.py`. It writes data/<dataset>_index.csv (one row per image) and
figures of data samples and few-shot examples to results/figures/.
"""
import urllib.request
import zipfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data"
FIG_DIR = ROOT / "results" / "figures"
SHOTS = 3  # few-shot examples per class
SEED = 0

DATASETS = {
    "chess": {
        "kaggle": "niteshfre/chessman-image-dataset",
        "labels": ["pawn", "rook", "bishop", "knight", "queen", "king"],
    },
    "rvlcdip": {
        "kaggle": "pdavpoojan/the-rvlcdip-dataset-test",
        "labels": ["letter", "form", "email", "handwritten", "advertisement", "scientific report",
                   "scientific publication", "specification", "file folder", "news article",
                   "budget", "invoice", "presentation", "questionnaire", "resume", "memo"],
    },
}


def load_image(path, max_side=768):
    """Open an image as RGB (transparent parts become white), longest side at most max_side pixels."""
    img = Image.open(ROOT / path)
    if img.mode in ("RGBA", "LA", "P"):
        img = img.convert("RGBA")
        img = Image.alpha_composite(Image.new("RGBA", img.size, "white"), img)
    img = img.convert("RGB")
    img.thumbnail((max_side, max_side))
    return img


def load_index(name):
    return pd.read_csv(DATA_DIR / f"{name}_index.csv")


def download(name):
    """Download the Kaggle zip (public, no login needed) and extract it to data/<name>/."""
    folder = DATA_DIR / name
    zip_path = DATA_DIR / f"{name}.zip"
    if not folder.exists():
        if not zip_path.exists():
            url = "https://www.kaggle.com/api/v1/datasets/download/" + DATASETS[name]["kaggle"]
            print("downloading", url)
            urllib.request.urlretrieve(url, zip_path)
        print("extracting", zip_path)
        zipfile.ZipFile(zip_path).extractall(folder)
    return folder


def build_index(name):
    """One row per readable image: image_id (class folder/file name), path, label, fewshot flag."""
    rows = []
    for path in sorted(download(name).rglob("*")):
        if not path.is_file():
            continue
        try:
            Image.open(path).verify()
        except Exception:
            print("skipping unreadable file", path)
            continue
        label = path.parent.name.lower().replace("_", " ")
        rows.append({"image_id": f"{path.parent.name}/{path.name}",
                     "path": path.relative_to(ROOT).as_posix(), "label": label})
    df = pd.DataFrame(rows)
    assert set(df.label) == set(DATASETS[name]["labels"]), set(df.label)

    # Three random examples per class are used in the few-shot prompts and excluded from few-shot testing.
    df["fewshot"] = False
    df.loc[df.groupby("label").sample(SHOTS, random_state=SEED).index, "fewshot"] = True
    df.to_csv(DATA_DIR / f"{name}_index.csv", index=False)
    return df


def show_grid(df, ncols, path, title_size=8):
    """Save a grid of images with their labels as titles (300 dpi)."""
    nrows = -(-len(df) // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(1.4 * ncols, 1.7 * nrows), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, (_, row) in zip(axes.flat, df.iterrows()):
        ax.imshow(load_image(row.path, 384))
        ax.set_title(row.label, fontsize=title_size)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for name, cfg in DATASETS.items():
        df = build_index(name)
        order = {label: i for i, label in enumerate(cfg["labels"])}
        counts = df.label.value_counts().reindex(cfg["labels"])
        print(f"\n{name}: {len(df)} images, {df.fewshot.sum()} few-shot examples\n{counts.to_string()}")

        # One random non-example image per class, and all few-shot examples, sorted by class.
        samples = df[~df.fewshot].groupby("label").sample(1, random_state=SEED)
        samples = samples.sort_values("label", key=lambda s: s.map(order))
        examples = df[df.fewshot].sort_values("label", key=lambda s: s.map(order), kind="stable")
        show_grid(samples, ncols=len(cfg["labels"]) if name == "chess" else 8, path=FIG_DIR / f"samples_{name}.png")
        show_grid(examples, ncols=9 if name == "chess" else 12, path=FIG_DIR / f"fewshot_{name}.png", title_size=7)
