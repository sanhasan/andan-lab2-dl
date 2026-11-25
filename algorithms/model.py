import numpy as np

from algorithms.core import Pipeline
from algorithms.layers import BatchNorm1d, Dense, Dropout, RBF, Residual


class ModelConfig:
    def __init__(
        self, family, hidden_layers=2, width=16, activation="swish",
        residual=False, batch_norm=False, dropout=0.0,
    ):
        self.family = family
        self.hidden_layers = hidden_layers
        self.width = width
        self.activation = activation
        self.residual = residual
        self.batch_norm = batch_norm
        self.dropout = dropout
        self.transform_count = hidden_layers + 1

        additions = []
        if residual:
            additions.append("Residual")
        if batch_norm:
            additions.append("BatchNorm")
        if dropout:
            additions.append(f"Dropout={dropout:g}")
        suffix = "базовая"
        if additions:
            suffix = "+".join(additions)
        self.label = f"{family}: {self.transform_count} преобраз., {suffix}"

    def to_dict(self):
        return {
            "family": self.family,
            "hidden_layers": self.hidden_layers,
            "width": self.width,
            "activation": self.activation,
            "residual": self.residual,
            "batch_norm": self.batch_norm,
            "dropout": self.dropout,
        }


def _hidden_kind(family, index):
    if family != "hybrid":
        return family
    if index % 2 == 0:
        return "dense"
    return "rbf"


def build_model(input_features, classes, config, seed):
    rng = np.random.default_rng(seed)
    modules = []
    width = config.width
    current_features = input_features

    for index in range(config.hidden_layers):
        if _hidden_kind(config.family, index) == "dense":
            transform = Dense(current_features, width, rng, activation=config.activation)
        else:
            transform = RBF(current_features, width, rng)

        if config.residual and index > 0:
            transform = Residual(transform)
        modules.append(transform)
        if config.batch_norm:
            modules.append(BatchNorm1d(width))
        if config.dropout:
            modules.append(Dropout(config.dropout, rng))
        current_features = width

    modules.append(Dense(current_features, classes, rng))
    return Pipeline(*modules)
