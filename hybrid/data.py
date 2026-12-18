import numpy as np
import pandas as pd


def load_dataset(csv_path, target_column=-1):
    df = pd.read_csv(csv_path).drop_duplicates().dropna()
    y = df.iloc[:, target_column].to_numpy(dtype=float)
    X = df.drop(df.columns[target_column], axis=1).to_numpy(dtype=float)
    return X, y


def split_data(X, y, train=0.7, val=0.15, seed=42):
    idx = np.random.default_rng(seed).permutation(len(X))
    X, y = X[idx], y[idx]
    a, b = int(train * len(X)), int((train + val) * len(X))
    return (X[:a], y[:a]), (X[a:b], y[a:b]), (X[b:], y[b:])


def normalize(train_X, *others):
    lo, hi = train_X.min(axis=0), train_X.max(axis=0)
    span = np.where(hi - lo == 0, 1.0, hi - lo)
    return tuple((A - lo) / span for A in (train_X, *others))


def prepare(csv_path):
    X, y = load_dataset(csv_path)
    (Xtr, ytr), (Xva, yva), (Xte, yte) = split_data(X, y)
    Xtr, Xva, Xte = normalize(Xtr, Xva, Xte)
    return (Xtr, ytr), (Xva, yva), (Xte, yte)