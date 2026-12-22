"""Inference for FIELD-MIND's exported 24-sensor gradient-boosted trees."""
import numpy as np


class UltrasonicTrees:
    def __init__(self, model):
        self.n_features_in_ = 24
        self.classes_ = np.asarray(model.classes_)
        self.base = model._raw_predict_init(np.zeros((1, 24)))[0]
        self.rate = model.learning_rate
        trees = [t.tree_ for t in model.estimators_.flat]
        self.depth = max(t.max_depth for t in trees)
        self.roots = np.cumsum([0] + [t.node_count for t in trees[:-1]])
        self.left = np.concatenate([t.children_left + offset for t, offset in zip(trees, self.roots)])
        self.right = np.concatenate([t.children_right + offset for t, offset in zip(trees, self.roots)])
        self.feature = np.concatenate([t.feature for t in trees])
        self.threshold = np.concatenate([t.threshold for t in trees])
        self.value = np.concatenate([t.value[:, 0, 0] for t in trees])

    def decision_function(self, X):
        x = np.asarray(X, dtype=np.float32)
        if x.ndim != 2 or x.shape[1] != self.n_features_in_ or not np.isfinite(x).all():
            raise ValueError("Expected 24 finite distances per row")
        rows = np.arange(len(x))[:, None]
        current = np.broadcast_to(self.roots, (len(x), len(self.roots)))
        for _ in range(self.depth):
            features = self.feature[current]
            go_left = x[rows, np.maximum(features, 0)].astype(np.float64) <= self.threshold[current]
            current = np.where(features < 0, current, np.where(go_left, self.left[current], self.right[current]))
        increments = self.value[current].reshape(len(x), -1, len(self.classes_))
        scores = np.tile(self.base, (len(x), 1))
        for stage in increments.transpose(1, 0, 2):
            scores += self.rate * stage
        return scores

    def predict_proba(self, X):
        scores = self.decision_function(X)
        weights = np.exp(scores - scores.max(axis=1, keepdims=True))
        return weights / weights.sum(axis=1, keepdims=True)

    def predict(self, X):
        return self.classes_[self.decision_function(X).argmax(axis=1)]
