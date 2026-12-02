"""Helpers shared by the scripts: prompts, label parsing, accuracy, confusion matrices and result files.

Run `python utils.py` after inference. It writes (all figures at 300 dpi):
  results/accuracy.csv                         accuracy of every model / dataset / setting
  results/predictions.xlsx                     image id vs prediction, one sheet per problem
  results/predictions_<dataset>.csv            the same tables as CSV
  results/figures/cm_<dataset>_<model>_<setting>.png   confusion matrices
  results/figures/accuracy.png                 zero-shot vs few-shot accuracy
"""
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import confusion_matrix

from data import DATASETS, load_index
from models import MODELS

ROOT = Path(__file__).parent
RESULTS = ROOT / "results"
PRED_DIR = RESULTS / "predictions"
FIG_DIR = RESULTS / "figures"
SETTINGS = {"zero": "zero-shot", "few": "few-shot"}
COLORS = {"zero": "#257de0", "few": "#f47230"}
BLUES = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])

# ---------------------------------------------------------------- prompts
TASK = {"chess": "Classify the chess piece shown in the image.",
        "rvlcdip": "Classify the type of the scanned document shown in the image."}
ANSWER = "Answer with exactly one label from the allowed labels and nothing else."


def build_messages(dataset, image, examples=()):
    """One user turn: task + allowed labels, optional labeled examples, then the test image.

    examples is a list of (image, label, uuid). Everything before the test image is identical
    for all test images, so vLLM computes it once and reuses it (prefix caching).
    """
    labels = ", ".join(DATASETS[dataset]["labels"])
    content = [{"type": "text", "text": f"{TASK[dataset]} The allowed labels are: {labels}.\n"}]
    if examples:
        content.append({"type": "text", "text": "Here are labeled examples.\n"})
        for i, (img, label, uuid) in enumerate(examples, 1):
            content += [{"type": "text", "text": f"Example {i}: "},
                        {"type": "image_pil", "image_pil": img, "uuid": uuid},
                        {"type": "text", "text": f" Label: {label}\n"}]
        content.append({"type": "text", "text": "Now classify this image: "})
    content += [{"type": "image_pil", "image_pil": image},
                {"type": "text", "text": f"\n{ANSWER}"}]
    return [{"role": "user", "content": content}]


def prompt_text(messages):
    """The prompt as plain text, with <image> where an image goes (for the report)."""
    return "".join("<image>" if part["type"] == "image_pil" else part["text"] for part in messages[0]["content"])


def parse_label(reply, labels):
    """Return the allowed label that appears first in the model's reply ('invalid' if none does)."""
    text = " ".join(re.sub(r"[^a-z]+", " ", reply.lower()).split())
    found = [(m.start(), label) for label in labels if (m := re.search(rf"\b{label}s?\b", text))]
    if not found:  # e.g. "e-mail" -> "e mail" -> "email"
        compact = text.replace(" ", "")
        found = [(compact.find(label.replace(" ", "")), label) for label in labels
                 if label.replace(" ", "") in compact]
    return min(found)[1] if found else "invalid"


# ---------------------------------------------------------------- results
def pred_path(dataset, model, setting):
    return PRED_DIR / f"{dataset}_{model}_{setting}.csv"


def load_run(dataset, model, setting):
    path = pred_path(dataset, model, setting)
    return pd.read_csv(path, keep_default_na=False) if path.exists() else None


def plot_confusion(df, dataset, title, path):
    """Confusion matrix with counts (rows: true class, columns: predicted class)."""
    labels = DATASETS[dataset]["labels"]
    cm = confusion_matrix(df.label, df.pred, labels=labels)  # 'invalid' replies are not in any column
    n = len(labels)
    ticks = labels if dataset == "chess" else range(n)
    fig, ax = plt.subplots(figsize=(4.4, 4.0) if n <= 6 else (7.0, 6.6))
    ax.imshow(cm, cmap=BLUES)
    for i in range(n):
        for j in range(n):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8 if n <= 6 else 6,
                    color="white" if cm[i, j] > 0.5 * cm.max() else "#191919")
    ax.set_xticks(range(n), ticks, rotation=45 if dataset == "chess" else 0)
    ax.set_yticks(range(n), ticks)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def plot_accuracy(table, path):
    """Grouped bars: accuracy of each model, zero-shot vs few-shot, one panel per dataset."""
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    names = [cfg["name"] for cfg in MODELS.values()]
    for ax, (dataset, title) in zip(axes, [("chess", "Problem 1: Chessman"), ("rvlcdip", "Problem 2: RVL-CDIP")]):
        for k, setting in enumerate(SETTINGS):
            rows = table[(table.dataset == dataset) & (table.setting == setting)].set_index("model")
            acc = [rows.accuracy.get(name, float("nan")) for name in names]  # nan: run not done
            x = [i + (k - 0.5) * 0.36 for i in range(len(names))]
            bars = ax.bar(x, acc, width=0.34, color=COLORS[setting], label=SETTINGS[setting])
            ax.bar_label(bars, labels=[f"{a:.1f}" if a == a else "" for a in acc],
                         fontsize=8, padding=2, color="#191919")
        ax.set_xticks(range(len(names)), [n.replace("OneVision", "OV") for n in names], fontsize=9)
        ax.set_title(title, fontsize=10)
        ax.set_ylim(0, 105)
        ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Accuracy (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, dpi=300)
    plt.close(fig)


def summarize():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    runtime = pd.read_csv(RESULTS / "runtime.csv").groupby(["dataset", "model", "setting"]).seconds.sum()
    rows = []
    for dataset in DATASETS:
        index = load_index(dataset)
        table = index[["image_id", "label", "fewshot"]].rename(columns={"fewshot": "is_fewshot_example"})
        for model, cfg in MODELS.items():
            for setting in SETTINGS:
                df = load_run(dataset, model, setting)
                if df is None:
                    continue
                correct = df.label == df.pred
                same = ~df.image_id.isin(index.image_id[index.fewshot])  # images tested in both settings
                rows.append({"dataset": dataset, "model": cfg["name"], "setting": setting, "images": len(df),
                             "accuracy": 100 * correct.mean(),
                             "accuracy_without_examples": 100 * correct[same].mean(),
                             "invalid_replies": int((df.pred == "invalid").sum()),
                             "seconds": runtime.get((dataset, model, setting), float("nan"))})
                plot_confusion(df, dataset, f"{cfg['name']}, {SETTINGS[setting]}",
                               FIG_DIR / f"cm_{dataset}_{model}_{setting}.png")
                preds = df[["image_id", "pred"]].rename(columns={"pred": f"{cfg['name']} {SETTINGS[setting]}"})
                table = table.merge(preds, on="image_id", how="left")
        table.to_csv(RESULTS / f"predictions_{dataset}.csv", index=False)
        sheet = "Problem 1 - Chessman" if dataset == "chess" else "Problem 2 - RVL-CDIP"
        mode = "a" if dataset != "chess" else "w"
        with pd.ExcelWriter(RESULTS / "predictions.xlsx", mode=mode, engine="openpyxl") as xw:
            table.to_excel(xw, sheet_name=sheet, index=False)

    acc = pd.DataFrame(rows)
    acc.to_csv(RESULTS / "accuracy.csv", index=False, float_format="%.2f")
    plot_accuracy(acc, FIG_DIR / "accuracy.png")
    print(acc.to_string(index=False, float_format="%.2f"))


if __name__ == "__main__":
    summarize()
