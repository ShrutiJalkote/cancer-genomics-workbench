"""Explore numeric embeddings exported by an upstream research model."""

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics.pairwise import cosine_similarity

from .cohort import csv_frame, numeric_columns, validate_identifiers


def demo_embeddings():
    rng = np.random.default_rng(77)
    groups = np.repeat(["Group A", "Group B", "Group C"], 30)
    values = rng.normal(size=(len(groups), 8))
    values[:, 0] += np.repeat([-3, 1, 3], 30)
    values[:, 1] += np.repeat([2, -3, 2], 30)
    frame = pd.DataFrame(values.round(5), columns=[f"emb_{i}" for i in range(1, 9)])
    frame.insert(0, "group", groups)
    frame.insert(0, "sample_id", [f"VECTOR-{i:03d}" for i in range(1, len(frame) + 1)])
    return frame


def read_embeddings(content):
    frame = csv_frame(content)
    validate_identifiers(frame, labeled=False)
    dimensions = [name for name in frame if name.startswith("emb_")]
    if len(dimensions) < 2 or len(frame) < 2:
        raise ValueError("Provide at least two rows and two emb_ columns.")
    numeric = numeric_columns(frame, dimensions)
    if numeric.isna().any().any():
        raise ValueError("Embedding coordinates must all be present.")
    groups = frame["group"].str.strip().replace("", "Unlabeled") if "group" in frame else "Unlabeled"
    return numeric.assign(sample_id=frame.sample_id, group=groups)


def project(frame):
    features = frame.filter(regex=r"^emb_")
    values = features.to_numpy(dtype=float, copy=True)
    # A common scale preserves directions and avoids overflow in dot products.
    scale = np.abs(values).max()
    if not scale or not np.any(values != values[0]):
        raise ValueError("Provide nonzero embeddings with variation across samples.")
    values /= scale
    reduced = PCA(n_components=2).fit_transform(values)
    points = frame.loc[:, ["sample_id", "group"]].assign(PC1=reduced[:, 0], PC2=reduced[:, 1])
    return points, values


def neighbors(points, values, index, count=8):
    query = values[index:index + 1]
    if not np.any(query):
        raise ValueError("Choose a nonzero vector for cosine similarity.")
    similarity = cosine_similarity(query, values)[0]
    eligible = np.flatnonzero(np.any(values, axis=1))
    ranked = eligible[np.argsort(-similarity[eligible], kind="stable")]
    ranked = ranked[ranked != index][:count]
    return points.iloc[ranked][["sample_id", "group"]].assign(Similarity=similarity[ranked])
