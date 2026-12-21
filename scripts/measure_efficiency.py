"""Inference cost of the SuperADD baseline: latency per image, peak GPU memory, loading time, memory-bank size.

Timing only: maps are not saved and no reported accuracy number depends on this script. As a sanity check the
map maximum of every timed image is compared with results/superadd_image_scores.csv.
- latency: model.predict(image tensor in RAM) -> (anomaly map, binary map) in NumPy, batch 1, wall clock with
  torch.cuda.synchronize(); includes pre/post-processing on CPU, excludes PNG decoding (reported separately).
- the first WARMUP images are run but not counted.
- loading: SuperADD.from_disk (DINOv3 weights + memory bank -> GPU). "cold" = the files were first evicted from
  the page cache (posix_fadvise), "warm" = loaded again in the same process.
One category per call; rows are added to / replaced in the csv. Run on an otherwise idle machine.

Usage: CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \
       SUPERADD_CONFIG=configs/superadd_test_public_withgood.json python scripts/measure_efficiency.py --category rice
"""
import argparse
import gc
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torchvision import transforms

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / 'superadd/utils'), str(ROOT / 'superadd/tracks/industrial/src')]  # this repository's code
from industrial.dataset import MVTecAD2Dataset
from industrial.model import SuperADD
from industrial.paths import get_dataset_path, get_model_path, get_weights_path


def evict(path):
    fd = os.open(path, os.O_RDONLY)
    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    os.close(fd)


def load(category):
    t = time.perf_counter()
    model = SuperADD.from_disk(get_model_path(category))
    torch.cuda.synchronize()
    return model, time.perf_counter() - t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--category', required=True)
    ap.add_argument('--n', type=int, default=30)
    ap.add_argument('--warmup', type=int, default=3)
    ap.add_argument('--out', type=Path, default=ROOT / 'results/efficiency.csv')
    a = ap.parse_args()
    assert str(ROOT) in sys.modules['industrial.model'].__file__, 'industrial is not imported from this repository'
    bank = Path(f'{get_model_path(a.category)}.npz').resolve()
    torch.cuda.init()
    for f in (bank, Path(get_weights_path('dinov3_vith16plus')).resolve()):
        evict(f)
    model, cold = load(a.category)
    static = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()

    data = MVTecAD2Dataset(get_dataset_path('mvtec_ad_2'), a.category, 'test_public', transform=transforms.ToTensor())
    pick = np.linspace(0, len(data) - 1, a.n + a.warmup).round().astype(int)  # spread over good/bad and lighting
    ref = pd.read_csv(ROOT / 'results/superadd_image_scores.csv').set_index(['category', 'label', 'stem']).score
    lat, read, diff, shape = [], [], [], None
    for k, i in enumerate(pick):
        t0 = time.perf_counter()
        sample = data[int(i)]
        t1 = time.perf_counter()
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        amap, _ = model.predict(sample.image)
        torch.cuda.synchronize()
        t3 = time.perf_counter()
        p = Path(sample.image_path)
        diff.append(abs(float(amap.astype(np.float16).max()) - ref[a.category, p.parent.name, p.stem]))
        shape = tuple(sample.image.shape)
        if k >= a.warmup:
            lat.append(t3 - t2)
            read.append(t1 - t0)
    peak_alloc, peak_res = torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()
    free, total = torch.cuda.mem_get_info()
    n_vec = [tuple(v.shape) for v in model.prototype_embeddings.values()]
    bank_gpu = sum(v.numel() * v.element_size() for v in model.prototype_embeddings.values())
    del model
    gc.collect()
    torch.cuda.empty_cache()
    model, warm = load(a.category)
    row = dict(category=a.category, image_w=shape[2], image_h=shape[1], resize_factor=model.preprocessing.resize_factor,
               batch=1, n_timed=len(lat), n_warmup=a.warmup, latency_p50_s=np.percentile(lat, 50),
               latency_p95_s=np.percentile(lat, 95), latency_mean_s=np.mean(lat), latency_min_s=min(lat),
               latency_max_s=max(lat), read_png_p50_s=np.median(read), load_cold_s=cold, load_warm_s=warm,
               gpu_mem_after_load_gib=static / 2**30, gpu_mem_peak_allocated_gib=peak_alloc / 2**30,
               gpu_mem_peak_reserved_gib=peak_res / 2**30, bank_file_bytes=bank.stat().st_size, bank_gpu_bytes=bank_gpu,
               bank_layers=len(n_vec), bank_vectors_per_layer=n_vec[0][0], bank_dim=n_vec[0][1],
               max_score_diff=max(diff), gpu=torch.cuda.get_device_name(), visible_gpu=os.environ.get('CUDA_VISIBLE_DEVICES', ''),
               gpu_total_gib=total / 2**30, torch=torch.__version__, cuda=torch.version.cuda, python=platform.python_version())
    t = pd.DataFrame([row])
    if a.out.exists():
        old = pd.read_csv(a.out)
        t = pd.concat([old[old.category != a.category], t], ignore_index=True)
    t.sort_values('category').to_csv(a.out, index=False, float_format='%.4f')
    for k, v in row.items():
        print(f'{k}: {v}')


if __name__ == '__main__':
    main()
