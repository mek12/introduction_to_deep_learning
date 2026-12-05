"""Veri okuma, bolme ve sadece egitim verisiyle normalizasyon."""
from pathlib import Path
import numpy as np
import pandas as pd
import json
from PIL import Image
import torch
from torch.nn import functional as F


def augment_batch(x, mean, std):
    """Normalize edilmis bir train batch'ine hafif, rastgele donusumler uygular."""
    # Parlakligi dogru uygulamak icin once [0, 1] RGB degerlerine don.
    rgb = x * std + mean
    flip = torch.rand(len(x), 1, 1, 1) < 0.5
    rgb = torch.where(flip, rgb.flip(-1), rgb)

    angle = (torch.rand(len(x)) * 2 - 1) * (15 * np.pi / 180)
    transform = torch.zeros(len(x), 2, 3)
    transform[:, 0, 0] = angle.cos()
    transform[:, 0, 1] = -angle.sin()
    transform[:, 1, 0] = angle.sin()
    transform[:, 1, 1] = angle.cos()
    grid = F.affine_grid(transform, rgb.shape, align_corners=False)
    rgb = F.grid_sample(rgb, grid, padding_mode='border', align_corners=False)

    brightness = 0.9 + 0.2 * torch.rand(len(x), 1, 1, 1)
    rgb = (rgb * brightness).clamp(0, 1)
    return (rgb - mean) / std


def load_data(max_images=3000, size=64, seed=42):
    folder = Path(__file__).resolve().parent.parent / 'cassava-leaf-disease-classification'
    frame = pd.read_csv(folder / 'train.csv')
    rng = np.random.default_rng(seed)
    ids = [[], [], []]
    # Once tum veri sinif oranlari korunarak bolunur. Alt ornek her bolumden alinir.
    for label in sorted(frame.label.unique()):
        indices = rng.permutation(frame.index[frame.label == label].to_numpy())
        a, b = int(.70 * len(indices)), int(.85 * len(indices))
        for destination, part in zip(ids, [indices[:a], indices[a:b], indices[b:]]):
            if max_images > 0:
                fraction = min(1, max_images / len(frame))
                part = part[:max(1, int(len(part) * fraction))]
            destination.extend(part.tolist())
    splits, manifests = [], {}
    for name, indices in zip(['train', 'validation', 'test'], ids):
        indices = rng.permutation(indices)
        rows = frame.loc[indices]
        loaded = []
        for filename in rows.image_id:
            with Image.open(folder / 'train_images' / filename) as im:
                loaded.append(np.asarray(im.convert('RGB').resize((size, size)), dtype='float32') / 255)
        x = np.stack(loaded).transpose(0, 3, 1, 2)
        splits.append((x, rows.label.to_numpy(dtype='int64')))
        manifests[name] = rows.to_dict(orient='records')
    # Kanal bazinda ortalama/std sadece egitim goruntulerinden hesaplanir.
    mean = splits[0][0].mean(axis=(0, 2, 3), keepdims=True)
    std = np.maximum(splits[0][0].std(axis=(0, 2, 3), keepdims=True), 1e-6)
    splits = [((x - mean) / std, y) for x, y in splits]
    names = json.loads((folder / 'label_num_to_disease_map.json').read_text())
    metadata = dict(size=size, mean=mean.ravel().tolist(), std=std.ravel().tolist(),
                    labels=names, manifests=manifests)
    return splits, metadata
