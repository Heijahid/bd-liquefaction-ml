"""Logistic regression implemented from scratch (numpy only).

Gradient descent with L2 regularisation, feature standardisation,
train/test split, ROC-AUC, and coefficient export for the web demo.
No scikit-learn: every step is visible and auditable.
"""
import json
import numpy as np


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


class LogisticRegression:
    def __init__(self, lr=0.1, epochs=2000, l2=1e-3):
        self.lr, self.epochs, self.l2 = lr, epochs, l2

    def fit(self, X, y):
        self.mu, self.sd = X.mean(0), X.std(0)
        Xs = (X - self.mu) / self.sd
        n, d = Xs.shape
        self.w, self.b = np.zeros(d), 0.0
        for _ in range(self.epochs):
            p = sigmoid(Xs @ self.w + self.b)
            err = p - y
            self.w -= self.lr * (Xs.T @ err / n + self.l2 * self.w)
            self.b -= self.lr * err.mean()
        return self

    def predict_proba(self, X):
        return sigmoid(((X - self.mu) / self.sd) @ self.w + self.b)

    def export_json(self, path, feature_names):
        with open(path, "w") as f:
            json.dump({"features": feature_names, "weights": self.w.tolist(),
                       "bias": float(self.b), "mean": self.mu.tolist(),
                       "std": self.sd.tolist()}, f, indent=2)


def roc_auc(y, p):
    order = np.argsort(p)
    ranks = np.empty(len(p)); ranks[order] = np.arange(1, len(p) + 1)
    pos, neg = y.sum(), len(y) - y.sum()
    return (ranks[y == 1].sum() - pos * (pos + 1) / 2) / (pos * neg)
