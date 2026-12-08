"""Per-image pixel confusion counts of the SuperADD binary maps, computed exactly as upstream test.py.

Upstream test.py (paper setting) per category:
  binary  = model.predict(...)[1]            (evaluation grid = input // evaluation_downscale, i.e. 1/4)
  gt      = dataset mask (NEAREST to image size, > 0.5) -> uint8 -> cv2.resize(INTER_LINEAR) to the
            binary shape; good images (no mask) -> zeros
  SegF1   = sklearn f1_score over all pixels of all images pooled (bad only, or bad + good when
            evaluate_good_images is true).
Pooled F1 = 2 TP / (2 TP + FP + FN), so storing TP/FP/FN per image reproduces it for any subset
(lighting condition, group, bootstrap sample).

Input: split binary maps from scripts/extract_superadd.py (<maps>/<category>/{good,bad}/<stem>_bin.png),
which are the same `binary_result` that test.py thresholds (no re-run of the model needed).

Usage: SUPERADD_CONFIG=configs/superadd_test_public_withgood.json \
       python -m eval.pixel_counts <maps dir> results/superadd_pixel_counts.csv
"""
import csv
import sys
from pathlib import Path

import cv2
import numpy as np
from torchvision import transforms

from industrial.dataset import MVTecAD2Dataset
from industrial.paths import get_dataset_path, get_root_config


def main(maps_dir: Path, out: Path):
    config = get_root_config()
    dataset_path = get_dataset_path('mvtec_ad_2')
    rows = []
    for category in config['categories']:
        data = MVTecAD2Dataset(dataset_path, category, 'test_public', transform=transforms.ToTensor())
        for sample in data:
            path = Path(sample.image_path)
            label = path.parent.name
            binary = cv2.imread(str(maps_dir / category / label / f'{path.stem}_bin.png'), cv2.IMREAD_UNCHANGED)
            binary = binary > 0
            # --- identical to upstream test.py ---
            if sample.mask is None:
                ground_truth = np.zeros_like(binary, dtype=np.uint8)
            else:
                ground_truth = sample.mask.numpy().astype(np.uint8)[0]
                ground_truth = cv2.resize(ground_truth, binary.shape[::-1], interpolation=cv2.INTER_LINEAR)
            gt = ground_truth > 0
            # -------------------------------------
            scene, lighting = path.stem.split('_', 1)
            rows.append(dict(category=category, label=label, scene=int(scene), lighting=lighting, stem=path.stem,
                             tp=int((binary & gt).sum()), fp=int((binary & ~gt).sum()),
                             fn=int((~binary & gt).sum()), n_pixels=int(binary.size)))
        print(category, 'done', flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f'wrote {len(rows)} rows to {out}')


if __name__ == '__main__':
    main(Path(sys.argv[1]), Path(sys.argv[2]))
