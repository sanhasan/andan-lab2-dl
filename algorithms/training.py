from time import perf_counter

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from algorithms.initialization import rbf_start_values_from_data
from algorithms.layers import RBF, Residual
from algorithms.losses import SoftArgMaxCrossEntropy
from algorithms.optimizers import AdaMax, clip_grad_norm


def initialize_rbf_centers(model, X, seed):
    if not hasattr(model, "modules"):
        return

    rng = np.random.default_rng(seed)
    sample_size = min(len(X), 4096)
    indices = rng.choice(len(X), size=sample_size, replace=False)
    values = X[indices]

    model.eval()
    for module in model.modules:
        layer = module
        if isinstance(module, Residual):
            layer = module.module
        if isinstance(layer, RBF):
            centers, log_gamma = rbf_start_values_from_data(values, layer.out_features, rng)
            layer.centers.data[:] = centers
            layer.log_gamma.data.fill(log_gamma)
        values = module.forward(values)
    model.train()


def predict_logits(model, X, batch_size=4096):
    model.eval()
    outputs = []
    for start in range(0, len(X), batch_size):
        batch = X[start : start + batch_size]
        outputs.append(model.forward(batch))
    return np.vstack(outputs)


def calculate_metrics(y_true, logits):
    predictions = np.argmax(logits, axis=1)
    undefined = float("nan")
    metrics = {
        "accuracy": float(accuracy_score(y_true, predictions)),
        "macro_f1": float(f1_score(y_true, predictions, average="macro")),
        "purchase_precision": undefined,
        "purchase_recall": undefined,
        "false_positive_rate": undefined,
        "false_negative_rate": undefined,
    }
    if logits.shape[1] == 2:
        recall = recall_score(y_true, predictions, labels=[0, 1], average=None, zero_division=0)
        precision = precision_score(
            y_true, predictions, pos_label=1, average="binary", zero_division=0
        )
        metrics["purchase_precision"] = float(precision)
        metrics["purchase_recall"] = float(recall[1])
        metrics["false_positive_rate"] = float(1 - recall[0])
        metrics["false_negative_rate"] = float(1 - recall[1])
    return metrics


def evaluate(model, X, y, batch_size=4096):
    logits = predict_logits(model, X, batch_size)
    loss = SoftArgMaxCrossEntropy().forward(logits, y)
    return loss, calculate_metrics(y, logits)


def capture_model_state(model):
    state = {"parameters": model.state_dict(), "batchnorm": []}
    modules = [model]
    while modules:
        module = modules.pop()
        if hasattr(module, "running_mean") and hasattr(module, "running_var"):
            state["batchnorm"].append((module.running_mean.copy(), module.running_var.copy()))
        modules.extend(reversed(module.children()))
    return state


def train_model(
    model, X_train, y_train, learning_rate=0.01, max_epochs=15, seed=42,
    batch_size=1024, weight_decay=1e-5, max_grad_norm=5.0,
):
    rng = np.random.default_rng(seed)
    initialize_rbf_centers(model, X_train, seed)
    criterion = SoftArgMaxCrossEntropy()
    parameters = model.parameters()
    optimizer = AdaMax(parameters, learning_rate=learning_rate, weight_decay=weight_decay)
    history = {
        "train_loss": [],
        "train_accuracy": [],
        "train_macro_f1": [],
        "gradient_norm": [],
    }
    started = perf_counter()

    sample_count = len(X_train)
    for _ in range(max_epochs):
        model.train()
        order = rng.permutation(sample_count)
        gradient_norms = []

        for start in range(0, sample_count, batch_size):
            batch = order[start : start + batch_size]
            optimizer.zero_grad()
            logits = model.forward(X_train[batch])
            criterion.forward(logits, y_train[batch])
            grad_logits = criterion.backward()
            model.backward(grad_logits)
            norm = clip_grad_norm(parameters, max_grad_norm)
            gradient_norms.append(norm)
            optimizer.step()

        train_loss, train_metrics = evaluate(model, X_train, y_train)
        history["train_loss"].append(train_loss)
        history["train_accuracy"].append(train_metrics["accuracy"])
        history["train_macro_f1"].append(train_metrics["macro_f1"])
        history["gradient_norm"].append(float(np.mean(gradient_norms)))

    return history, perf_counter() - started
