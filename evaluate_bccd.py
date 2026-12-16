"""Evaluate the BloodCell AI counter against the public BCCD dataset.

BCCD (https://github.com/Shenggan/BCCD_Dataset) ships Pascal-VOC XML boxes for
RBC, WBC and Platelets on 364 smear images, so ground-truth counts are known.

Usage
-----
    git clone --depth 1 https://github.com/Shenggan/BCCD_Dataset.git
    python evaluate_bccd.py --bccd BCCD_Dataset/BCCD --split test
    python evaluate_bccd.py --bccd BCCD_Dataset/BCCD --split trainval --sweep   # tune on trainval only

Report numbers from a split you did NOT tune on (e.g. tune on trainval, report on test).

Metrics
-------
* Count error per class: |predicted - true| per image (mean), and the pooled
  "counted X of Y" ratio.
* Box-matched precision / recall / F1 per class (greedy IoU matching, IoU >= --iou).
"""
from __future__ import annotations

import argparse
import json
import os
import xml.etree.ElementTree as ET
from dataclasses import asdict, replace
from typing import Dict, List, Tuple

import cv2
import numpy as np

from processing import CELL_TYPES, Settings, run_pipeline

NAME_MAP = {"RBC": "RBC", "WBC": "WBC", "Platelets": "Platelet"}


def read_ids(bccd: str, split: str) -> List[str]:
    if split == "all":
        return sorted(f[:-4] for f in os.listdir(os.path.join(bccd, "JPEGImages")) if f.endswith(".jpg"))
    path = os.path.join(bccd, "ImageSets", "Main", f"{split}.txt")
    with open(path) as fh:
        return [ln.strip() for ln in fh if ln.strip()]


def read_boxes(xml_path: str) -> List[Tuple[str, Tuple[int, int, int, int]]]:
    out = []
    for obj in ET.parse(xml_path).getroot().iter("object"):
        name = NAME_MAP.get(obj.findtext("name"))
        if name is None:
            continue
        bb = obj.find("bndbox")
        x1, y1, x2, y2 = (int(float(bb.findtext(k))) for k in ("xmin", "ymin", "xmax", "ymax"))
        out.append((name, (x1, y1, x2 - x1, y2 - y1)))
    return out


def iou(a, b) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    union = aw * ah + bw * bh - inter
    return inter / union if union else 0.0


def match(pred: List[Tuple[int, int, int, int]], gt: List[Tuple[int, int, int, int]], thr: float) -> int:
    """Greedy one-to-one matching by descending IoU. Returns number of true positives."""
    pairs = sorted(((iou(p, g), i, j) for i, p in enumerate(pred) for j, g in enumerate(gt)), reverse=True)
    used_p, used_g, tp = set(), set(), 0
    for score, i, j in pairs:
        if score < thr:
            break
        if i in used_p or j in used_g:
            continue
        used_p.add(i)
        used_g.add(j)
        tp += 1
    return tp


def evaluate(bccd: str, ids: List[str], settings: Settings, iou_thr: float = 0.5, verbose: bool = False) -> Dict:
    per_img = []
    tot = {t: {"pred": 0, "true": 0, "tp": 0, "abs_err": 0} for t in CELL_TYPES}
    for n, img_id in enumerate(ids, 1):
        bgr = cv2.imread(os.path.join(bccd, "JPEGImages", f"{img_id}.jpg"))
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        res = run_pipeline(rgb, settings)
        gt = read_boxes(os.path.join(bccd, "Annotations", f"{img_id}.xml"))
        row = {"image": img_id}
        for t in CELL_TYPES:
            p_boxes = [b for b, l in zip(res.boxes, res.labels) if l == t]
            g_boxes = [b for c, b in gt if c == t]
            tp = match(p_boxes, g_boxes, iou_thr)
            tot[t]["pred"] += len(p_boxes)
            tot[t]["true"] += len(g_boxes)
            tot[t]["tp"] += tp
            tot[t]["abs_err"] += abs(len(p_boxes) - len(g_boxes))
            row[f"{t}_pred"], row[f"{t}_true"] = len(p_boxes), len(g_boxes)
        per_img.append(row)
        if verbose and n % 25 == 0:
            print(f"  {n}/{len(ids)} images", flush=True)

    n_img = max(1, len(per_img))
    summary = {}
    for t, v in tot.items():
        prec = v["tp"] / v["pred"] if v["pred"] else 0.0
        rec = v["tp"] / v["true"] if v["true"] else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        summary[t] = {
            "true_total": v["true"],
            "pred_total": v["pred"],
            "matched": v["tp"],
            "mean_abs_count_error_per_image": round(v["abs_err"] / n_img, 3),
            "pooled_count_ratio": round(v["pred"] / v["true"], 3) if v["true"] else None,
            "precision": round(prec, 3),
            "recall": round(rec, 3),
            "f1": round(f1, 3),
        }
    # per-image exact/near agreement on the RBC count (the headline number)
    rbc_err = [abs(r["RBC_pred"] - r["RBC_true"]) / r["RBC_true"] for r in per_img if r["RBC_true"]]
    summary["images"] = len(per_img)
    summary["rbc_images_within_10pct"] = round(float(np.mean([e <= 0.10 for e in rbc_err])), 3) if rbc_err else None
    summary["rbc_median_pct_error"] = round(float(np.median(rbc_err)) * 100, 1) if rbc_err else None
    return {"summary": summary, "per_image": per_img}


def print_report(rep: Dict, title: str):
    s = rep["summary"]
    print(f"\n=== {title} ({s['images']} images) ===")
    print(f"{'type':<9}{'true':>7}{'pred':>7}{'matched':>9}{'MAE/img':>9}{'prec':>7}{'rec':>7}{'F1':>7}")
    for t in CELL_TYPES:
        v = s[t]
        print(f"{t:<9}{v['true_total']:>7}{v['pred_total']:>7}{v['matched']:>9}"
              f"{v['mean_abs_count_error_per_image']:>9}{v['precision']:>7}{v['recall']:>7}{v['f1']:>7}")
    print(f"RBC count within 10% on {s['rbc_images_within_10pct']} of images; median RBC error {s['rbc_median_pct_error']}%")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bccd", required=True, help="path to the BCCD folder (contains Annotations, JPEGImages, ImageSets)")
    ap.add_argument("--split", default="test", choices=["train", "val", "trainval", "test", "all"])
    ap.add_argument("--limit", type=int, default=0, help="only the first N images (0 = all)")
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--no-split", action="store_true", help="disable watershed (baseline)")
    ap.add_argument("--no-classify", action="store_true", help="disable RBC/WBC/platelet classification")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VAL", help="override any Settings field")
    ap.add_argument("--out", default="", help="write JSON report here")
    args = ap.parse_args()

    s = Settings()
    if args.no_split:
        s = replace(s, split_touching=False)
    if args.no_classify:
        s = replace(s, classify=False)
    for kv in args.set:
        k, v = kv.split("=")
        cur = getattr(s, k)
        s = replace(s, **{k: type(cur)(v) if not isinstance(cur, bool) else v.lower() in ("1", "true", "yes")})

    ids = read_ids(args.bccd, args.split)
    if args.limit:
        ids = ids[: args.limit]
    rep = evaluate(args.bccd, ids, s, args.iou, verbose=True)
    rep["settings"] = asdict(s)
    rep["split"] = args.split
    print_report(rep, f"BCCD {args.split}")
    if args.out:
        with open(args.out, "w") as fh:
            json.dump(rep, fh, indent=2)
        print(f"\nSaved {args.out}")


if __name__ == "__main__":
    main()
