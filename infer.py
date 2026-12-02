"""Zero-shot and few-shot image classification with one MLLM (batched with vLLM).

Examples:
    python infer.py --model qwen                                  # both datasets, both settings
    python infer.py --model gemma --dataset chess --setting zero

Predictions are appended to results/predictions/<dataset>_<model>_<setting>.csv after every
batch, so an interrupted run continues where it stopped.
"""
import argparse
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
from vllm import SamplingParams

from data import DATASETS, SEED, SHOTS, load_image, load_index
from models import MODELS, load_model
from utils import PRED_DIR, RESULTS, build_messages, parse_label, pred_path, prompt_text

BATCH = 512  # test images sent to vLLM at once (vLLM schedules them in GPU batches itself)


def run(llm, model, dataset, setting, limit=None):
    index = load_index(dataset)
    # Problem 1(a) tests every Chessman image; all other runs leave out the few-shot examples.
    test = index if (dataset == "chess" and setting == "zero") else index[~index.fewshot]
    examples = []
    if setting == "few":  # 3 examples per class, in a fixed shuffled order
        shots = index[index.fewshot].sample(frac=1, random_state=SEED)
        examples = [(load_image(r.path), r.label, f"{dataset}/{r.image_id}") for r in shots.itertuples()]

    out = pred_path(dataset, model, setting)
    if out.exists():  # resume
        test = test[~test.image_id.isin(pd.read_csv(out).image_id)]
    test = test.head(limit) if limit else test
    print(f"\n== {MODELS[model]['name']} | {dataset} | {setting}-shot | {len(test)} images to classify")
    if len(test) == 0:
        return
    (RESULTS / "prompts").mkdir(exist_ok=True)
    (RESULTS / "prompts" / f"{dataset}_{setting}.txt").write_text(prompt_text(build_messages(dataset, None, examples)))

    labels = DATASETS[dataset]["labels"]
    params = SamplingParams(temperature=0.0, max_tokens=16)  # greedy decoding
    start = time.time()
    with ThreadPoolExecutor(8) as pool:
        for i in range(0, len(test), BATCH):
            batch_start = time.time()
            batch = test.iloc[i:i + BATCH]
            images = pool.map(load_image, batch.path)
            outputs = llm.chat([build_messages(dataset, img, examples) for img in images], params, use_tqdm=False)
            replies = [o.outputs[0].text.strip() for o in outputs]
            pd.DataFrame({"image_id": batch.image_id, "label": batch.label, "reply": replies,
                          "pred": [parse_label(r, labels) for r in replies]}
                         ).to_csv(out, mode="a", header=not out.exists(), index=False)
            seconds = time.time() - batch_start
            log = RESULTS / "runtime.csv"  # one row per batch, so interrupted runs are still timed
            pd.DataFrame([{"dataset": dataset, "model": model, "setting": setting, "images": len(batch),
                           "seconds": seconds}]).to_csv(log, mode="a", header=not log.exists(), index=False)
            done = i + len(batch)
            rate = done / (time.time() - start)
            print(f"  {done}/{len(test)} images | batch of {len(batch)}: {seconds:.1f} s | "
                  f"{rate:.1f} img/s | {(len(test) - done) / rate / 60:.1f} min left", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=MODELS)
    parser.add_argument("--dataset", nargs="+", default=list(DATASETS), choices=DATASETS)
    parser.add_argument("--setting", nargs="+", default=["zero", "few"], choices=["zero", "few"])
    parser.add_argument("--limit", type=int, help="classify only the first N images (quick test)")
    args = parser.parse_args()

    PRED_DIR.mkdir(parents=True, exist_ok=True)
    max_images = 1 + SHOTS * max(len(DATASETS[d]["labels"]) for d in args.dataset)  # 49 for RVL-CDIP
    llm = load_model(args.model, max_images)
    for dataset in args.dataset:
        for setting in args.setting:
            run(llm, args.model, dataset, setting, args.limit)
