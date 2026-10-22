"""
Tiny, dependency-free runtime for the trained ML models.

The random forests and the logistic regression are trained with scikit-learn, then saved as plain JSON.
The website (and later the phone app) only needs NumPy to use them - no scikit-learn version problems.
"""
import json

import numpy as np


def forest_to_json(rf, feature_names, classes):
    trees = []
    for est in rf.estimators_:
        t = est.tree_
        val = t.value[:, 0, :]
        val = val / np.maximum(val.sum(1, keepdims=True), 1e-9)
        trees.append(dict(left=t.children_left.tolist(), right=t.children_right.tolist(), feat=t.feature.tolist(),
                          thr=[float(v) for v in t.threshold], value=np.round(val, 5).tolist()))
    return dict(kind="forest", features=list(feature_names), classes=[str(c) for c in classes], trees=trees)


def gbm_to_json(gb, feature_names):
    """sklearn GradientBoostingClassifier (binary, init='zero') -> JSON"""
    trees = []
    for est in gb.estimators_[:, 0]:
        t = est.tree_
        trees.append(dict(left=t.children_left.tolist(), right=t.children_right.tolist(), feat=t.feature.tolist(),
                          thr=[float(v) for v in t.threshold], value=[float(v) for v in t.value[:, 0, 0]]))
    return dict(kind="gbm", features=list(feature_names), lr=float(gb.learning_rate), init=0.0, trees=trees)


def logreg_to_json(lr, feature_names, mean, scale):
    return dict(kind="logreg", features=list(feature_names), coef=lr.coef_[0].tolist(), intercept=float(lr.intercept_[0]),
                mean=list(map(float, mean)), scale=list(map(float, scale)))


class Forest:
    def __init__(self, d):
        self.features, self.classes = d["features"], d["classes"]
        self.trees = [(np.array(t["left"]), np.array(t["right"]), np.array(t["feat"]), np.array(t["thr"]),
                       np.array(t["value"])) for t in d["trees"]]

    def predict_proba(self, feats):
        x = np.array([float(feats[k]) for k in self.features])
        acc = np.zeros(len(self.classes))
        for left, right, feat, thr, value in self.trees:
            n = 0
            while left[n] != -1:
                n = left[n] if x[feat[n]] <= thr[n] else right[n]
            acc += value[n]
        return acc / len(self.trees)


class GBM:
    def __init__(self, d):
        self.features, self.lr, self.init = d["features"], d["lr"], d["init"]
        self.classes = ["0", "1"]
        self.trees = [(np.array(t["left"]), np.array(t["right"]), np.array(t["feat"]), np.array(t["thr"]),
                       np.array(t["value"])) for t in d["trees"]]

    def raw(self, x):
        s = self.init
        for left, right, feat, thr, value in self.trees:
            n = 0
            while left[n] != -1:
                n = left[n] if x[feat[n]] <= thr[n] else right[n]
            s += self.lr * value[n]
        return s

    def predict_proba(self, feats):
        x = np.array([float(feats[k]) for k in self.features])
        p = 1 / (1 + np.exp(-self.raw(x)))
        return np.array([1 - p, p])


class LogReg:
    def __init__(self, d):
        self.features = d["features"]
        self.coef, self.b = np.array(d["coef"]), d["intercept"]
        self.mean, self.scale = np.array(d["mean"]), np.array(d["scale"])

    def predict_proba(self, feats):
        x = (np.array([float(feats[k]) for k in self.features]) - self.mean) / self.scale
        p = float(1 / (1 + np.exp(-(x @ self.coef + self.b))))
        return np.array([1 - p, p])


def load(path):
    d = json.load(open(path))
    return {"forest": Forest, "gbm": GBM, "logreg": LogReg}[d["kind"]](d)
