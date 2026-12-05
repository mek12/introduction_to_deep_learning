"""Cassava: yalnizca MLP egitimi, dogrulama ve test.

Calistirma: python train_mlp.py
Model mimarisi models.py dosyasindadir.
"""
import argparse
import copy
import json
import random
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from data import load_data, augment_batch
from models import MLP


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)


def loader(split, batch_size, shuffle=False, seed=42):
    x, y = split
    dataset = TensorDataset(torch.from_numpy(x), torch.from_numpy(y))
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle,
                      generator=torch.Generator().manual_seed(seed))


def predict(model, data_loader):
    model.eval()
    with torch.no_grad():
        return torch.cat([model(x) for x, _ in data_loader]).numpy()


def fit(model, splits, metadata, args, folder):
    train_loader = loader(splits[0], args.batch_size, True, args.seed)
    val_loader = loader(splits[1], args.batch_size)
    criterion = nn.CrossEntropyLoss()
    mean = torch.tensor(metadata['mean']).reshape(1, 3, 1, 1)
    std = torch.tensor(metadata['std']).reshape(1, 3, 1, 1)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    best_loss, best_state, best_epoch = float('inf'), None, 0
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        train_sum = 0.0
        for x, y in train_loader:
            if args.augment:
                x = augment_batch(x, mean, std)
            optimizer.zero_grad()
            output = model(x)
            loss = criterion(output, y)
            loss.backward()
            optimizer.step()
            train_sum += loss.item() * len(x)
        model.eval()
        val_sum = 0.0
        with torch.no_grad():
            for x, y in val_loader:
                val_sum += criterion(model(x), y).item() * len(x)
        train_loss = train_sum / len(splits[0][0])
        val_loss = val_sum / len(splits[1][0])
        history.append(dict(epoch=epoch, train_loss=train_loss, validation_loss=val_loss))
        if val_loss < best_loss:
            best_loss, best_epoch = val_loss, epoch
            best_state = copy.deepcopy(model.state_dict())
        print(f'{folder.name:18s} epoch {epoch:02d}/{args.epochs} '
              f'train={train_loss:.4f} val={val_loss:.4f}', flush=True)
    model.load_state_dict(best_state)
    torch.save(model.state_dict(), folder / 'weights.pt')
    pd.DataFrame(history).to_csv(folder / 'history.csv', index=False)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot([h['epoch'] for h in history], [h['train_loss'] for h in history], label='Train')
    ax.plot([h['epoch'] for h in history], [h['validation_loss'] for h in history], label='Validation')
    ax.set(xlabel='Epoch', ylabel='Cross entropy')
    ax.legend()
    fig.tight_layout()
    fig.savefig(folder / 'loss.png', dpi=150)
    plt.close(fig)
    return best_epoch


def classification_metrics(y, prediction):
    matrix = np.zeros((5, 5), dtype=int)
    np.add.at(matrix, (y, prediction), 1)
    tp = np.diag(matrix)
    precision = tp / np.maximum(matrix.sum(axis=0), 1)
    recall = tp / np.maximum(matrix.sum(axis=1), 1)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    metrics = dict(accuracy=float((y == prediction).mean()), macro_F1=float(f1.mean()),
                   balanced_accuracy=float(recall.mean()))
    return metrics, matrix, precision, recall, f1


def run_experiment(args):
    splits, metadata = load_data(args.max_images, args.image_size, args.seed)
    majority = int(np.bincount(splits[0][1], minlength=5).argmax())
    baseline = np.full_like(splits[2][1], majority)
    baseline_metrics = classification_metrics(splits[2][1], baseline)[0]
    output_folder = args.output
    output_folder.mkdir(parents=True, exist_ok=True)
    metadata['split_sizes'] = {key: len(x) for (key, (x, _)) in zip(['train', 'validation', 'test'], splits)}
    metadata['config'] = vars(args) | {'output': str(args.output)}
    metadata['augmentation'] = (dict(horizontal_flip_probability=0.5, rotation_degrees=15,
                                      brightness=[0.9, 1.1]) if args.augment else None)
    (output_folder / 'data_info.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    print(f"computer_vision: {metadata['split_sizes']}", flush=True)
    rows = [dict(task='vision', model='majority_baseline', **baseline_metrics)]
    name = 'mlp'
    seed_everything(args.seed)
    model = MLP(3 * args.image_size ** 2, 5)
    folder = output_folder / name
    folder.mkdir(exist_ok=True)
    best_epoch = fit(model, splits, metadata, args, folder)
    # Test, model secimi bittikten sonra kullanilir.
    output = predict(model, loader(splits[2], args.batch_size))
    pred = output.argmax(axis=1)
    y = splits[2][1]
    metrics, matrix, precision, recall, f1 = classification_metrics(y, pred)
    pd.DataFrame(matrix, index=range(5), columns=range(5)).to_csv(folder / 'confusion_matrix.csv')
    pd.DataFrame(dict(label=range(5), disease=[metadata['labels'][str(i)] for i in range(5)], precision=precision, recall=recall, F1=f1, support=matrix.sum(axis=1))).to_csv(folder / 'class_metrics.csv', index=False)
    predictions = pd.DataFrame(metadata['manifests']['test'])
    predictions['prediction'] = pred
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(matrix, cmap='Blues')
    for i in range(5):
        for j in range(5):
            ax.text(j, i, str(matrix[i, j]), ha='center', va='center')
    ax.set(xticks=range(5), yticks=range(5), xlabel='Predicted label', ylabel='True label')
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(folder / 'confusion_matrix.png', dpi=150)
    plt.close(fig)
    predictions.to_csv(folder / 'predictions.csv', index=False)
    metrics.update(best_epoch=best_epoch, parameters=sum(p.numel() for p in model.parameters()))
    (folder / 'metrics.json').write_text(json.dumps(metrics, indent=2), encoding='utf-8')
    rows.append(dict(task='vision', model=name, **metrics))
    print(f'computer_vision/{name}: {metrics}', flush=True)
    pd.DataFrame(rows).to_csv(output_folder / 'comparison.csv', index=False)
    return rows


def main():
    parser = argparse.ArgumentParser(description='Cassava: MLP egitimi')
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parent / 'results_mlp')
    parser.add_argument('--max-images', type=int, default=3000, help='0=tum goruntuler')
    parser.add_argument('--image-size', type=int, default=64)
    parser.add_argument('--augment', action='store_true', help='Yalnizca train goruntulerine hafif veri artirma')
    args = parser.parse_args()
    args.model = 'mlp'
    if args.epochs < 1 or args.batch_size < 1 or args.lr <= 0:
        parser.error('Epoch, batch-size ve lr pozitif olmali.')
    if args.image_size < 4 or args.max_images < 0:
        parser.error('image-size >= 4 ve max-images >= 0 olmali.')
    if 0 < args.max_images < 100:
        parser.error('En az 100 goruntu veya 0 (tum veri) kullanin.')
    torch.set_num_threads(4)
    seed_everything(args.seed)
    run_experiment(args)
    print(f'Sonuclar: {args.output.resolve()}')


if __name__ == '__main__':
    main()

