"""Re-run SuperADD inference on test_public and save anomaly maps split by good/bad.

Upstream test.py saves predictions by basename only, so a good map is overwritten by the
bad map with the same name (e.g. good/000_regular -> bad/000_regular). This script calls the
same model.predict with the trained memory banks and keeps both.

Output: <out>/<category>/{good,bad}/<stem>.npy (float16 anomaly map) and <stem>_bin.png,
plus <out>/<category>/threshold.txt (threshold from train split, see README).

Usage (from the repo root, conda env activated):
    SUPERADD_CONFIG=configs/superadd_test_public_withgood.json \
        python scripts/extract_superadd.py --out superadd/outputs/maps_split [category ...]

The maps used for results/ were produced with this script (originally at
~/MVTecAD2/analysis_lighting/extract_superadd.py, output path hard-coded) on 2026-10-20.
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
from torchvision import transforms
from tqdm import tqdm

from industrial.dataset import MVTecAD2Dataset
from industrial.model import SuperADD
from industrial.paths import get_root_config, get_dataset_path, get_model_path


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--out', type=Path, required=True, help='output directory for split maps')
    parser.add_argument('categories', nargs='*', help='default: all categories in config')
    args = parser.parse_args()

    config = get_root_config()
    dataset_path = get_dataset_path('mvtec_ad_2')
    categories = args.categories or config['categories']
    for category in categories:
        model = SuperADD.from_disk(get_model_path(category))
        data = MVTecAD2Dataset(dataset_path, category, 'test_public', transform=transforms.ToTensor())
        for sample in tqdm(data, desc=category, file=sys.stdout):
            path = Path(sample.image_path)
            out_dir = args.out / category / path.parent.name  # good | bad
            out_dir.mkdir(parents=True, exist_ok=True)
            anomaly_map, binary = model.predict(sample.image)
            np.save(out_dir / f'{path.stem}.npy', anomaly_map.astype(np.float16))
            cv2.imwrite(str(out_dir / f'{path.stem}_bin.png'), binary)
        (args.out / category / 'threshold.txt').write_text(f'{model.threshold}\n')
        del model


if __name__ == '__main__':
    main()
