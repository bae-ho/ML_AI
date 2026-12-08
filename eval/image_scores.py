"""Build the per-image score table from split anomaly maps (scripts/extract_superadd.py output).

Image score = max of the raw anomaly map (no threshold normalisation). Normalising scores is one
of the planned interventions, so the baseline deliberately uses the raw value.

Usage: python -m eval.image_scores <maps dir> results/superadd_image_scores.csv
"""
import csv
import sys
from pathlib import Path

import numpy as np

EXPECTED = {  # test_public (good, bad) counts per category
    'can': (72, 90), 'fabric': (66, 90), 'fruit_jelly': (20, 60), 'rice': (42, 90),
    'sheet_metal': (24, 90), 'vial': (35, 105), 'wallplugs': (60, 90), 'walnuts': (60, 90),
}


def main(maps_dir: Path, out: Path):
    rows = []
    for category, (n_good, n_bad) in EXPECTED.items():
        for label, n in [('good', n_good), ('bad', n_bad)]:
            files = sorted((maps_dir / category / label).glob('*.npy'))
            assert len(files) == n, f'{category}/{label}: {len(files)} maps, expected {n}'
            for f in files:
                scene, lighting = f.stem.split('_', 1)
                score = float(np.load(f).astype(np.float32).max())
                rows.append(dict(category=category, label=label, scene=int(scene), lighting=lighting,
                                 stem=f.stem, score=repr(score)))
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f'wrote {len(rows)} rows to {out}')


if __name__ == '__main__':
    main(Path(sys.argv[1]), Path(sys.argv[2]))
