from algorithms.model import ModelConfig


def tuning_candidates(family):
    candidates = []
    if family == "rbf":
        for width, rate in [(12, 0.005), (16, 0.01)]:
            for activation in ("identity", "softplus", "swish"):
                candidates.append((width, activation, rate))
    else:
        for activation in ("elu", "softplus", "swish"):
            candidates.append((16, activation, 0.01))
    return candidates


def experiment_configs(family):
    depths = (2, 3, 4)
    if family == "hybrid":
        depths = (3, 4, 5)

    configs = []
    for depth in depths:
        configs.append((f"depth_{depth}", ModelConfig(family, hidden_layers=depth - 1)))

    configs.append(("residual", ModelConfig(family, hidden_layers=3, residual=True)))
    configs.append(("batch_norm", ModelConfig(family, hidden_layers=3, batch_norm=True)))
    configs.append(("dropout", ModelConfig(family, hidden_layers=3, dropout=0.2)))
    configs.append((
        "all_regularizers",
        ModelConfig(family, hidden_layers=3, residual=True, batch_norm=True, dropout=0.2),
    ))
    return configs
