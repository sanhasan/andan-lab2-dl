import numpy as np

from algorithms.losses import SoftArgMaxCrossEntropy
from algorithms.model import ModelConfig, build_model
from algorithms.training import calculate_metrics, predict_logits, train_model


MIN_PRECISION = 0.65
MIN_RECALL = 0.65
FALLBACK_PRECISION = 0.60


def purchase_decision_logits(logits, threshold):
    scores = logits.copy()
    scores[:, 1] -= np.log(threshold / (1 - threshold))
    return scores


def purchase_selection_score(row):
    if row["val_purchase_recall"] < MIN_RECALL or row["val_purchase_precision"] < FALLBACK_PRECISION:
        return None
    return (
        row["val_purchase_precision"] >= MIN_PRECISION,
        row["val_macro_f1"],
        row["val_purchase_recall"],
        -row["val_loss"],
    )


def tune_purchase(tuning_data, epochs, seed):
    X_fit, y_fit, X_val, y_val = tuning_data
    architectures = [
        ("dense", 2, "elu", False),
        ("dense", 2, "swish", False),
        ("dense", 3, "swish", True),
        ("hybrid", 2, "softplus", False),
        ("hybrid", 3, "elu", False),
    ]
    thresholds = np.linspace(0.10, 0.60, 21)
    trials = []
    best = None
    best_score = None

    for family, depth, activation, batch_norm in architectures:
        model_seed = seed + (100 if family == "dense" else 300)
        for width in (16, 32):
            for rate in (0.005, 0.01):
                config = ModelConfig(family, depth, width, activation, batch_norm=batch_norm)
                model = build_model(X_fit.shape[1], 2, config, model_seed)
                history, elapsed = train_model(
                    model, X_fit, y_fit, max_epochs=epochs, learning_rate=rate, seed=model_seed,
                )
                logits = predict_logits(model, X_val)
                loss = SoftArgMaxCrossEntropy().forward(logits, y_val)
                for threshold in thresholds:
                    metrics = calculate_metrics(y_val, purchase_decision_logits(logits, threshold))
                    qualifies = (
                        metrics["purchase_precision"] >= MIN_PRECISION
                        and metrics["purchase_recall"] >= MIN_RECALL
                    )
                    row = config.to_dict()
                    row.update({
                        "decision_threshold": float(threshold),
                        "learning_rate": rate,
                        "seed": model_seed,
                        "parameter_count": model.count_parameters(),
                        "transform_count": config.transform_count,
                        "trained_epochs": epochs,
                        "training_samples": len(X_fit),
                        "elapsed_seconds": elapsed,
                        "val_loss": loss,
                        "val_accuracy": metrics["accuracy"],
                        "val_macro_f1": metrics["macro_f1"],
                        "val_purchase_precision": metrics["purchase_precision"],
                        "val_purchase_recall": metrics["purchase_recall"],
                        "meets_validation_targets": qualifies,
                    })
                    trials.append(row)
                    score = purchase_selection_score(row)
                    if score is not None and (best_score is None or score > best_score):
                        best_score = score
                        best = (model, config, row, history)
                print(f"  {family}, {depth} скрытых, {activation}, width={width}, lr={rate:g}", flush=True)

    return best, trials
