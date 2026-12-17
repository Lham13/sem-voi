"""Rebuild the compact, specimen-held-out replay from official processed HCCI crops."""
import argparse
import base64
import io
from PIL import Image
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter, uniform_filter

BINS = 8
ROOT = Path(__file__).resolve().parent


def encode(image):
    """Compute a label-free texture code for every pixel of one acquired image."""
    x = image.astype(np.float32)
    lo, hi = np.percentile(x, [1, 99])
    x = np.clip((x - lo) / max(hi - lo, 1e-6), 0, 1).astype(np.float32)
    smooth = gaussian_filter(x, 2.0)
    residual = x - gaussian_filter(x, 1.0)
    roughness = np.sqrt(np.maximum(uniform_filter(residual**2, 25), 0))
    spread = np.sqrt(np.maximum(uniform_filter(x*x, 25) - uniform_filter(x, 25)**2, 0))

    def scale(a):
        low, high = np.percentile(a, [5, 95])
        return np.clip((a - low) / max(1e-6, high-low), 0, 1)

    code = np.zeros(x.shape, dtype=np.int32)
    for feature in (smooth, scale(roughness), scale(spread)):
        code = BINS * code + np.minimum((feature*BINS).astype(np.int32), BINS-1)
    return code, [float(x.std()), float(residual.std())]


def regularize(h):
    cube = h.reshape((BINS,)*3)
    return gaussian_filter(cube.astype(float), 0.65).ravel()


def build(folder):
    index = json.loads((folder/'index.json').read_text())
    assert not index['synthetic']
    regions = index['regions']
    assert len(regions) == 12 and len({r['roi'] for r in regions}) == 12
    groups = sorted({r['specimen'] for r in regions})
    assert len(groups) == 3
    views = ['bse_low', 'se_low', 'bse_high', 'se_high']
    labels, stats, photo, pics = {}, {}, {}, {}
    for r in regions:
        i = r['roi']
        y = np.load(folder/'labels'/f'{i}.npy').astype(bool)
        assert y.shape == (1024,1024)
        pics[i] = {}
        labels[i] = float(y.mean()*100)
        for v in views:
            x = np.load(folder/'images'/f'{i}__{v}.npy')
            assert x.shape == y.shape
            buf = io.BytesIO()
            Image.fromarray(x).resize((256,256),Image.Resampling.LANCZOS).save(buf,format='JPEG',quality=84)
            pics[i][v] = 'data:image/jpeg;base64,'+base64.b64encode(buf.getvalue()).decode()
            code, photo[i,v] = encode(x)
            # Separate unlabeled counts and supervised training targets.
            stats[i,v] = (np.bincount(code.ravel(), minlength=BINS**3),
                          np.bincount(code[y], minlength=BINS**3))
        print('Encoded', i, flush=True)

    def predict(train, test):
        # Fold-specific empirical probability of carbide given the texture bin.
        lookup = {}
        for v in views:
            n, positive = np.sum([stats[r['roi'],v] for r in train], axis=0)
            prior = positive.sum()/n.sum()
            lookup[v] = (regularize(positive)+64*prior)/(regularize(n)+64)
        records = []
        for r in test:
            i = r['roi']
            assert r['specimen'] not in {t['specimen'] for t in train}
            observations = {}
            for v in views:
                counts = stats[i,v][0]
                p = lookup[v]
                frac = 100*float(counts @ p)/counts.sum()
                ambiguity = float(counts @ (4*p*(1-p)))/counts.sum()
                observations[v] = dict(fraction=frac, features=[frac, ambiguity, *photo[i,v]])
            records.append(dict(roi=i, specimen=r['specimen'], reference=labels[i],
                       cost={v:float(r['views'][v]['dwell_s'])*counts.sum() for v in views},
                       observations=observations))
        return records

    folds = []
    for g in groups:
        train = [r for r in regions if r['specimen'] != g]
        test = [r for r in regions if r['specimen'] == g]
        inner = []
        for val in sorted(set(groups)-{g}):
            inner += predict([r for r in train if r['specimen']!=val],
                             [r for r in train if r['specimen']==val])
        assert len(test)==4 and len(inner)==8
        folds.append(dict(held_out=g, inner=inner, test=predict(train,test),
                          mean=float(np.mean([labels[t['roi']] for t in train]))))
    return folds, pics


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('processed', type=Path, help='Official starter data/processed directory')
    args = parser.parse_args()
    target = ROOT/'data'/'folds.json'
    folds, pics = build(args.processed)
    (target.parent/'thumbnails.json').write_text(json.dumps(pics))
    target.write_text(json.dumps(folds, indent=2, allow_nan=False)+'\n')
    print('Saved', target)
