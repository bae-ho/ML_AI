"""C-2 step 1: run a trained SuperADD model on VALIDATION good images (regular lighting only) and on
synthetic lighting variants of them (2 spotlight, 2 gradient, 2 exposure per image; pre-registered
ranges in industrial/synthetic_lighting.py). test_public is not touched.

Saves <out>/<category>/<stem>__<variant>.npz with the anomaly map A and the low-pass log luminance L
of the (synthetic) input, both on the evaluation grid, plus params.json with the sampled parameters.

Usage (model from SUPERADD_CONFIG's models_dir):
  SUPERADD_CONFIG=configs/superadd_test_public_withgood.json \
      python scripts/c2_fit_inference.py --out superadd/outputs/c2/fit/baseline [category ...]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torchvision import transforms
from tqdm import tqdm

from industrial import synthetic_lighting as sl
from industrial.dataset import MVTecAD2Dataset
from industrial.illumination import log_lowpass
from industrial.model import SuperADD
from industrial.paths import get_dataset_path, get_model_path, get_root_config

SEED = 20261208
CATEGORIES = ['can', 'fabric', 'fruit_jelly', 'rice', 'sheet_metal', 'vial', 'wallplugs', 'walnuts']
VARIANTS = [('clean', None), ('spotlight_0', 'spotlight'), ('spotlight_1', 'spotlight'),
            ('gradient_0', 'gradient'), ('gradient_1', 'gradient'), ('exposure_0', 'exposure'),
            ('exposure_1', 'exposure')]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--limit', type=int, default=None, help='smoke test: first N validation images')
    ap.add_argument('categories', nargs='*')
    args = ap.parse_args()
    config = get_root_config()
    dataset_path = get_dataset_path('mvtec_ad_2')
    for category in args.categories or config['categories']:
        cat_id = CATEGORIES.index(category)  # fixed order -> identical synthetic set for every model
        model = SuperADD.from_disk(get_model_path(category))
        data = MVTecAD2Dataset(dataset_path, category, 'validation', transform=transforms.ToTensor())
        out_dir = args.out / category
        out_dir.mkdir(parents=True, exist_ok=True)
        params_log = {}
        n = len(data) if args.limit is None else min(args.limit, len(data))
        for i in tqdm(range(n), desc=category, file=sys.stdout):
            sample = data[i]
            stem = Path(sample.image_path).stem
            rng = np.random.default_rng([SEED, cat_id, i])
            x = sample.image  # (3, H, W) in [0, 1]
            for name, kind in VARIANTS:
                if kind is None:
                    xs = x
                else:
                    params = sl.sample(rng, kind)
                    params_log[f'{stem}__{name}'] = params
                    xs = sl.apply(x, sl.log_gain_field(params, x.shape[-2], x.shape[-1]))
                with torch.no_grad():
                    A, _ = model.predict(xs)
                L = log_lowpass(xs.permute(1, 2, 0).numpy(), A.shape)
                np.savez(out_dir / f'{stem}__{name}.npz', A=A.astype(np.float16), L=L.astype(np.float16))
        (out_dir / 'params.json').write_text(json.dumps(params_log, indent=1))
        del model
        torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
