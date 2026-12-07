"""Seoul Bike: yalnizca GRU egitimi, dogrulama ve test.

Calistirma: python train_gru.py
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

from data import load_data
from models import TimeSeriesGRU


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


def fit(model, splits, args, folder):
    train_loader = loader(splits[0], args.batch_size, True, args.seed)
    val_loader = loader(splits[1], args.batch_size)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=args.lr_factor,
        patience=args.lr_patience, threshold=0.0, threshold_mode='abs',
        min_lr=args.min_lr,
    )
    best_loss, best_state, best_epoch = float('inf'), None, 0
    epochs_without_improvement = 0
    history = []
    for epoch in range(1, args.epochs + 1):
        learning_rate = optimizer.param_groups[0]['lr']
        model.train()
        train_sum = 0.0
        for x, y in train_loader:
            optimizer.zero_grad()
            output = model(x)
            loss = criterion(output, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_sum += loss.item() * len(x)
        model.eval()
        val_sum = 0.0
        with torch.no_grad():
            for x, y in val_loader:
                val_sum += criterion(model(x), y).item() * len(x)
        train_loss = train_sum / len(splits[0][0])
        val_loss = val_sum / len(splits[1][0])
        if val_loss < best_loss:
            best_loss, best_epoch = val_loss, epoch
            best_state = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        # Scheduler ve erken durdurma yalnizca validation kaybini kullanir.
        scheduler.step(val_loss)
        next_lr = optimizer.param_groups[0]['lr']
        history.append(dict(epoch=epoch, train_loss=train_loss, validation_loss=val_loss,
                            learning_rate=learning_rate, next_learning_rate=next_lr))
        print(f'{folder.name:18s} epoch {epoch:02d}/{args.epochs} '
              f'train={train_loss:.4f} val={val_loss:.4f} lr={learning_rate:.2g}', flush=True)
        if next_lr < learning_rate:
            print(f'Validation iyilesmedi: sonraki epoch lr={next_lr:.2g}', flush=True)
        if epochs_without_improvement >= args.patience:
            print(f'Erken durdurma: {args.patience} epoch validation iyilesmedi. '
                  f'En iyi epoch: {best_epoch}', flush=True)
            break
    model.load_state_dict(best_state)
    torch.save(model.state_dict(), folder / 'weights.pt')
    pd.DataFrame(history).to_csv(folder / 'history.csv', index=False)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot([h['epoch'] for h in history], [h['train_loss'] for h in history], label='Train')
    ax.plot([h['epoch'] for h in history], [h['validation_loss'] for h in history], label='Validation')
    ax.set(xlabel='Epoch', ylabel='MSE (standardized)')
    ax.legend()
    fig.tight_layout()
    fig.savefig(folder / 'loss.png', dpi=150)
    plt.close(fig)
    return dict(best_epoch=best_epoch, best_validation_loss=best_loss,
                epochs_trained=len(history), stopped_early=len(history) < args.epochs)


def regression_metrics(y, prediction):
    error = prediction - y
    total = np.sum((y - y.mean())**2)
    return dict(MAE=float(np.mean(np.abs(error))), RMSE=float(np.sqrt(np.mean(error**2))),
                R2=float(1 - np.sum(error**2) / total) if total > 0 else None)


def run_experiment(args):
    splits, metadata, baseline = load_data()
    original_y = splits[2][1].ravel() * metadata['std'] + metadata['mean']
    baseline_metrics = regression_metrics(original_y, baseline)
    output_folder = args.output
    output_folder.mkdir(parents=True, exist_ok=True)
    metadata['split_sizes'] = {key: len(x) for (key, (x, _)) in zip(['train', 'validation', 'test'], splits)}
    metadata['config'] = vars(args) | {'output': str(args.output)}
    (output_folder / 'data_info.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    print(f"time_series: {metadata['split_sizes']}", flush=True)
    rows = [dict(task='time_series', model='previous_day_baseline', **baseline_metrics)]
    name = 'gru'
    seed_everything(args.seed)
    model = TimeSeriesGRU()
    folder = output_folder / name
    folder.mkdir(exist_ok=True)
    training_info = fit(model, splits, args, folder)
    # Test, model secimi bittikten sonra kullanilir.
    output = predict(model, loader(splits[2], args.batch_size))
    y = splits[2][1].ravel() * metadata['std'] + metadata['mean']
    pred = np.maximum(0, output.ravel() * metadata['std'] + metadata['mean'])
    metrics = regression_metrics(y, pred)
    predictions = pd.DataFrame(dict(date=metadata['target_dates'][-len(y):], actual=y, prediction=pred, previous_day=baseline))
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(y[:168], label='Actual')
    ax.plot(pred[:168], label='Prediction')
    ax.set(xlabel='Hour (first test week)', ylabel='Rented bike count')
    ax.legend()
    fig.tight_layout()
    fig.savefig(folder / 'predictions.png', dpi=150)
    plt.close(fig)
    predictions.to_csv(folder / 'predictions.csv', index=False)
    metrics.update(training_info, parameters=sum(p.numel() for p in model.parameters()))
    (folder / 'metrics.json').write_text(json.dumps(metrics, indent=2), encoding='utf-8')
    rows.append(dict(task='time_series', model=name, **metrics))
    print(f'time_series/{name}: {metrics}', flush=True)
    pd.DataFrame(rows).to_csv(output_folder / 'comparison.csv', index=False)
    return rows


def main():
    parser = argparse.ArgumentParser(description='Seoul Bike: GRU egitimi')
    parser.add_argument('--epochs', type=int, default=100, help='Maksimum epoch sayisi')
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--patience', type=int, default=15, help='Erken durdurma bekleme suresi')
    parser.add_argument('--lr-patience', type=int, default=4, help='LR azaltmadan once beklenen epoch')
    parser.add_argument('--lr-factor', type=float, default=0.5, help='LR azaltma carpani')
    parser.add_argument('--min-lr', type=float, default=1e-6)
    parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parent / 'results_gru')
    args = parser.parse_args()
    args.model = 'gru'
    if args.epochs < 1 or args.batch_size < 1 or args.lr <= 0:
        parser.error('Epoch, batch-size ve lr pozitif olmali.')
    if args.patience < 1 or args.lr_patience < 0:
        parser.error('Patience pozitif, lr-patience sifir veya pozitif olmali.')
    if not 0 < args.lr_factor < 1 or not 0 < args.min_lr <= args.lr:
        parser.error('lr-factor 0 ile 1 arasinda, min-lr pozitif ve lr degerinden kucuk/esit olmali.')
    torch.set_num_threads(4)
    seed_everything(args.seed)
    run_experiment(args)
    print(f'Sonuclar: {args.output.resolve()}')


if __name__ == '__main__':
    main()

