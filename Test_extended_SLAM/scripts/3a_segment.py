"""Schritt 3a: Panoptische Segmentierung der Kamerabilder (OneFormer Cityscapes, MIT-Lizenz).

Laeuft lokal auf GPU oder CPU. Schreibt je Bild ein PNG: Kanal 0 = Klasse, Kanal 1 = Instanznummer (Autos usw.).
"""
import os
import sys
import time

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
import cv2
import numpy as np
import torch
from transformers import OneFormerForUniversalSegmentation, OneFormerProcessor

from common import *

EVERY = 2
NAME = "shi-labs/oneformer_cityscapes_swin_large"


def main():
    dev = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    out = CLEAN / "labels"
    out.mkdir(parents=True, exist_ok=True)
    proc = OneFormerProcessor.from_pretrained(NAME)
    model = OneFormerForUniversalSegmentation.from_pretrained(NAME).eval().float().to(dev)
    save_json(CLEAN / "label_names.json", model.config.id2label)
    todo = [x["file"] for x in load_json(EXTRACT / "images.json")][::EVERY]
    t0 = time.time()
    for n, f in enumerate(todo):
        dst = out / (f[:-4] + ".png")
        if dst.exists():
            continue
        im = cv2.cvtColor(cv2.imread(str(EXTRACT / "images" / f)), cv2.COLOR_BGR2RGB)
        x = proc(images=im, task_inputs=["panoptic"], return_tensors="pt")
        with torch.inference_mode():
            o = model(**{k: v.to(dev) for k, v in x.items()})
        r = proc.post_process_panoptic_segmentation(o, target_sizes=[im.shape[:2]], label_ids_to_fuse=set())[0]
        seg = r["segmentation"].cpu().numpy().astype(np.int32)
        lab = np.full(seg.shape, 255, np.uint8)
        ins = np.zeros(seg.shape, np.uint8)
        for s in r["segments_info"]:
            m = seg == s["id"]
            lab[m], ins[m] = s["label_id"], min(s["id"], 255)
        cv2.imwrite(str(dst), np.dstack([lab, ins, np.zeros_like(lab)]))
        if n % 20 == 0:
            print(f"{n + 1}/{len(todo)}  {time.time() - t0:.0f} s", flush=True)
    print("fertig", flush=True)


if __name__ == "__main__":
    main()
