"""C-2 step 3: apply the illumination-aware threshold map to test_public (evaluation only).

For every test image: D from the image itself (no lighting label), A' = A / (1 + beta D),
binary = upstream post-processing(A', thr) with the model's own threshold and post-processing
parameters. Writes the same layout as scripts/extract_superadd.py
(<out>/<category>/{good,bad}/<stem>.npy and <stem>_bin.png) so eval.image_scores and
eval.pixel_counts work unchanged. No model inference (uses the saved anomaly maps).

Usage: python scripts/c2_apply.py --maps <split maps> --data superadd/data/mvtec_ad_2 \
          --models superadd/models --ref superadd/outputs/c2/reference --beta configs/c2_beta_baseline.json \
          --out superadd/outputs/c2/test_baseline
"""
import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

from industrial.illumination import adjust, deviation, log_lowpass, read_rgb01
from industrial.model import PostProcessing


def work(job):
    a_path, img_path, out_dir, mu, q, beta, thr, pp = job
    A = np.load(a_path).astype(np.float32)
    rgb = read_rgb01(img_path)
    D = deviation(log_lowpass(rgb, A.shape), mu, q)
    A2 = adjust(A, D, beta)
    binary = PostProcessing(**pp)(A2, thr)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / a_path.name, A2.astype(np.float16))
    cv2.imwrite(str(out_dir / f'{a_path.stem}_bin.png'), (np.asarray(binary) > 0).astype(np.uint8) * 255)
    return float(D.mean())


def main():
    ap = argparse.ArgumentParser()
    for k in ['maps', 'data', 'models', 'ref', 'beta', 'out']:
        ap.add_argument(f'--{k}', type=Path, required=True)
    ap.add_argument('--workers', type=int, default=16)
    args = ap.parse_args()
    betas = json.loads(args.beta.read_text())
    jobs = []
    for category, beta in betas.items():
        cfg = json.load(open(args.models / f'{category}.json'))
        c = cfg['constructor']
        pp = dict(closing_radius=c['closing_radius'], closing_angles=c['closing_angles'],
                  closing_lower_threshold=c['closing_lower_threshold'], binary_erosion=c['binary_erosion'])
        thr = cfg['trained']['threshold']
        ref = np.load(args.ref / f'{category}.npz')
        for label in ['good', 'bad']:
            for a_path in sorted((args.maps / category / label).glob('*.npy')):
                img = args.data / category / 'test_public' / label / f'{a_path.stem}.png'
                jobs.append((a_path, img, args.out / category / label, ref['mu'], ref['q'], beta, thr, pp))
    with Pool(args.workers) as pool:
        means = pool.map(work, jobs, chunksize=4)
    print(f'wrote {len(jobs)} adjusted maps to {args.out} (mean D {np.mean(means):.4f})')


if __name__ == '__main__':
    main()
