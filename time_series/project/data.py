"""Veri okuma, bolme ve sadece egitim verisiyle normalizasyon."""
from pathlib import Path
import numpy as np
import pandas as pd


def load_data(window=24):
    frame = pd.read_csv(Path(__file__).resolve().parent.parent / 'SeoulBikeData.csv', encoding='latin1')
    dates = pd.to_datetime(frame['Date'], dayfirst=True) + pd.to_timedelta(frame['Hour'], unit='h')
    order = np.argsort(dates.to_numpy())
    frame = frame.iloc[order].reset_index(drop=True)
    dates = dates.iloc[order].reset_index(drop=True)
    if not (dates.diff().dropna() == pd.Timedelta(hours=1)).all():
        raise ValueError('Saatlik seri kesintisiz ve benzersiz olmali.')
    # Tek degiskenli tahmin: hava durumu gibi gelecekte bilinmeyen bilgiler kullanilmaz.
    values = frame['Rented Bike Count'].to_numpy(dtype='float32')
    train_end, val_end = int(len(values) * .70), int(len(values) * .85)
    mean, std = float(values[:train_end].mean()), float(values[:train_end].std())
    scaled = (values - mean) / max(std, 1e-8)
    x = np.array([scaled[i-window:i] for i in range(window, len(values))])[:, None, :]
    y = scaled[window:, None]
    target_indices = np.arange(window, len(values))
    masks = [target_indices < train_end,
             (target_indices >= train_end) & (target_indices < val_end), target_indices >= val_end]
    splits = [(x[m], y[m]) for m in masks]
    metadata = dict(mean=mean, std=std, window=window, train_end=train_end, val_end=val_end,
                    target_dates=dates.iloc[window:].astype(str).tolist())
    # Her test saati icin onceki 24 saat gercek gozlemdir (rolling one-step forecast).
    baseline = values[target_indices[masks[2]] - 24]
    return splits, metadata, baseline
