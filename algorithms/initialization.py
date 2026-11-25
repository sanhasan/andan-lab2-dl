import numpy as np


def dense_start_values(in_features, out_features, rng):
    weights = rng.uniform(-0.1, 0.1, size=(in_features, out_features))
    return weights, np.zeros(out_features)


def rbf_start_values(in_features, out_features, rng):
    centers = rng.normal(0.0, 0.5, size=(out_features, in_features))
    gamma = 1 / max(1, in_features)
    return centers, np.full(out_features, np.log(gamma))


def rbf_start_values_from_data(values, out_features, rng):
    replace = len(values) < out_features
    indices = rng.choice(len(values), size=out_features, replace=replace)
    centers = values[indices].copy()
    centers += rng.normal(0.0, 1e-3, size=centers.shape)

    distances = np.empty((len(centers), len(centers)))
    for j, center in enumerate(centers):
        distances[j] = ((centers - center)**2).sum(axis=1)

    positive = distances[distances > 1e-10]
    median_distance = 1.0
    if len(positive):
        median_distance = float(np.median(positive))
    gamma = np.clip(1 / median_distance, 1e-4, 10)
    return centers, np.log(gamma)
