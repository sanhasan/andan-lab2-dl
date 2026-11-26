import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from algorithms.activations import make_activation
from algorithms.layers import RBF, Residual
from algorithms.losses import SoftArgMaxCrossEntropy
from algorithms.model import ModelConfig, build_model
from algorithms.training import calculate_metrics, capture_model_state, evaluate, predict_logits, train_model
from data.dataset import load_and_prepare_dataset
from experiments.configurations import experiment_configs, tuning_candidates
from experiments.purchase_tuning import (
    FALLBACK_PRECISION, MIN_PRECISION, MIN_RECALL, purchase_decision_logits, tune_purchase,
)
from plots.experiment_plots import (
    plot_class_distribution,
    plot_complexity,
    plot_confusion,
    plot_family_comparison,
    plot_learning_curves,
    plot_tuning,
)


FAMILIES = ("dense", "rbf", "hybrid")


def _write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def _class_counts(labels, class_names):
    counts = {}
    for i, name in enumerate(class_names):
        counts[name] = int(np.sum(labels == i))
    return counts


def _tuning_data(dataset, sample_size, seed):
    X_fit, X_val, y_fit, y_val = train_test_split(
        dataset.X_train, dataset.y_train, test_size=0.2,
        random_state=seed, stratify=dataset.y_train,
    )
    if sample_size < len(X_fit):
        X_fit, _, y_fit, _ = train_test_split(
            X_fit, y_fit, train_size=sample_size, random_state=seed, stratify=y_fit,
        )
    return X_fit, y_fit, X_val, y_val


def build_experiment_model(input_features, classes, config, seed):
    model = build_model(input_features, classes, config, seed)
    if config.family != "rbf" or config.activation == "identity":
        return model

    modules = []
    for module in model.modules:
        modules.append(module)
        layer = module
        if isinstance(module, Residual):
            layer = module.module
        if isinstance(layer, RBF):
            modules.append(make_activation(config.activation))
    model.modules = modules
    return model


def tune_configuration(name, config, tuning_data, classes, epochs, seed):
    X_fit, y_fit, X_val, y_val = tuning_data
    rows = []
    best_score = None
    for width, activation, learning_rate in tuning_candidates(config.family):
        settings = config.to_dict()
        settings["width"] = width
        settings["activation"] = activation
        candidate = ModelConfig(**settings)
        model = build_experiment_model(X_fit.shape[1], classes, candidate, seed)
        history, _ = train_model(
            model, X_fit, y_fit, learning_rate=learning_rate, max_epochs=epochs, seed=seed,
        )
        val_loss, metrics = evaluate(model, X_val, y_val)
        row = {
            "family": config.family,
            "experiment": name,
            "hidden_layers": config.hidden_layers,
            "width": width,
            "activation": activation,
            "learning_rate": learning_rate,
            "parameter_count": model.count_parameters(),
            "epochs": epochs,
            "train_loss": history["train_loss"][-1],
            "train_accuracy": history["train_accuracy"][-1],
            "train_macro_f1": history["train_macro_f1"][-1],
            "val_loss": val_loss,
            "val_accuracy": metrics["accuracy"],
            "val_macro_f1": metrics["macro_f1"],
        }
        rows.append(row)
        score = (row["val_macro_f1"], -val_loss)
        if best_score is None or score > best_score:
            best_score = score
            best_config = candidate
            best_candidate = row

    return best_config, best_candidate, rows


def fit_configurations(dataset, args, tuning_data):
    tuning_rows = []
    rows = []
    histories = {}
    trained = {}

    for family_index, family in enumerate(FAMILIES):
        seed = args.random_state + 100 * (family_index + 1)
        histories[family] = {}
        print(f"\nПодбор и обучение: {family}", flush=True)
        for name, config in experiment_configs(family):
            config, chosen, candidates = tune_configuration(
                name, config, tuning_data, dataset.classes, args.tuning_epochs, seed,
            )
            tuning_rows.extend(candidates)
            model = build_experiment_model(dataset.input_features, dataset.classes, config, seed)
            rate = chosen["learning_rate"]
            history, elapsed = train_model(
                model, dataset.X_train, dataset.y_train,
                learning_rate=rate, max_epochs=args.epochs, seed=seed,
            )
            row = {"family": family, "experiment": name}
            row.update(config.to_dict())
            row.update({
                "seed": seed,
                "learning_rate": rate,
                "transform_count": config.transform_count,
                "parameter_count": model.count_parameters(),
                "refit_epochs": args.epochs,
                "elapsed_seconds": elapsed,
                "train_loss": history["train_loss"][-1],
                "train_accuracy": history["train_accuracy"][-1],
                "train_macro_f1": history["train_macro_f1"][-1],
                "val_loss": chosen["val_loss"],
                "val_accuracy": chosen["val_accuracy"],
                "val_macro_f1": chosen["val_macro_f1"],
            })
            rows.append(row)
            histories[family][name] = history
            trained[family, name] = (model, config)
            print(f"  {name}: val macro-F1={row['val_macro_f1']:.4f}, эпох={args.epochs}", flush=True)
    return rows, tuning_rows, histories, trained


def save_model(model, config, path, purchase_threshold=None):
    state = capture_model_state(model)
    arrays = {}
    for i, value in enumerate(state["parameters"]):
        arrays[f"parameter_{i}"] = value
    for i, (mean, variance) in enumerate(state["batchnorm"]):
        arrays[f"batchnorm_mean_{i}"] = mean
        arrays[f"batchnorm_var_{i}"] = variance
    arrays["config_json"] = np.array(json.dumps(config.to_dict()))
    if purchase_threshold is not None:
        arrays["purchase_threshold"] = np.array(purchase_threshold)
    np.savez_compressed(path, **arrays)


def save_purchase_results(dataset, tuning_data, args, result_dir, image_dir):
    if dataset.classes != 2 or dataset.class_names[1] != "purchase":
        return

    print("\nДополнительный подбор для класса покупки", flush=True)
    best, trials = tune_purchase(tuning_data, args.epochs, args.random_state)
    pd.DataFrame(trials).to_csv(result_dir / "purchase_tuning.csv", index=False)
    if best is None:
        print("По validation не найден подходящий вариант для класса покупки.", flush=True)
        return
    save_selected_purchase_model(dataset, best, result_dir, image_dir)


def save_selected_purchase_model(dataset, best, result_dir, image_dir):
    model, config, chosen, history = best
    row = chosen.copy()
    row["experiment"] = "purchase_tuned"
    row["selection_rule"] = "val_macro_f1_with_minimum_purchase_precision_and_recall"
    row["validation_precision_floor"] = MIN_PRECISION if chosen["meets_validation_targets"] else FALLBACK_PRECISION
    row["validation_recall_floor"] = MIN_RECALL
    row["train_loss"] = history["train_loss"][-1]
    row["train_accuracy"] = history["train_accuracy"][-1]
    row["train_macro_f1"] = history["train_macro_f1"][-1]

    threshold = row["decision_threshold"]
    logits = predict_logits(model, dataset.X_test)
    row["test_loss"] = SoftArgMaxCrossEntropy().forward(logits, dataset.y_test)
    decisions = purchase_decision_logits(logits, threshold)
    for name, value in calculate_metrics(dataset.y_test, decisions).items():
        row[f"test_{name}"] = value

    summary_path = result_dir / "summary.csv"
    summary = pd.read_csv(summary_path)
    summary = summary[summary["experiment"] != "purchase_tuned"]
    summary = pd.concat([summary, pd.DataFrame([row])], ignore_index=True)
    summary.to_csv(summary_path, index=False)

    save_model(model, config, result_dir / "best_model.npz", purchase_threshold=threshold)
    _write_json(result_dir / "best_model.json", row)
    plot_confusion(dataset.y_test, decisions, dataset.class_names, image_dir)
    print("\nМодель для класса покупки\n", pd.Series(row).to_string(), flush=True)


def run(args):
    result_dir = Path(args.result_dir)
    image_dir = Path(args.image_dir)
    result_dir.mkdir(parents=True, exist_ok=True)
    image_dir.mkdir(parents=True, exist_ok=True)

    dataset = load_and_prepare_dataset(
        uci_dataset_id=args.uci_dataset_id, cache_path=args.cache_path,
        target_column=args.target_column, label_names=args.label_names,
        numeric_features=args.numeric_features, categorical_features=args.categorical_features,
        test_size=args.test_size, random_state=args.random_state,
    )
    dataset_info = {
        "raw_shape": dataset.raw_shape,
        "encoded_features": dataset.input_features,
        "class_names": dataset.class_names,
        "class_counts": dataset.class_counts,
        "missing_by_column": dataset.missing_by_column,
        "train_shape": dataset.X_train.shape,
        "test_shape": dataset.X_test.shape,
        "train_class_counts": _class_counts(dataset.y_train, dataset.class_names),
        "test_class_counts": _class_counts(dataset.y_test, dataset.class_names),
        "uci_dataset_id": args.uci_dataset_id,
        "test_size": args.test_size,
        "random_state": args.random_state,
        "numeric_features": args.numeric_features,
        "categorical_features": args.categorical_features,
    }
    tuning_data = _tuning_data(dataset, args.tuning_samples, args.random_state)
    dataset_info["tuning_train_shape"] = tuning_data[0].shape
    dataset_info["validation_shape"] = tuning_data[2].shape

    majority_class = np.bincount(dataset.y_train).argmax()
    baseline_logits = np.zeros((len(dataset.y_test), dataset.classes))
    baseline_logits[:, majority_class] = 1
    baseline = calculate_metrics(dataset.y_test, baseline_logits)
    dataset_info["test_baseline"] = baseline

    plot_class_distribution(dataset.class_counts, image_dir / "class_distribution.png")
    print(json.dumps(dataset_info, ensure_ascii=False), flush=True)
    rows, tuning_rows, histories, trained = fit_configurations(dataset, args, tuning_data)
    best_row = rows[0]

    for row in rows:
        if (row["val_macro_f1"], -row["val_loss"]) > (best_row["val_macro_f1"], -best_row["val_loss"]):
            best_row = row
        family = row["family"]
        experiment = row["experiment"]
        model, _ = trained[family, experiment]
        loss, metrics = evaluate(model, dataset.X_test, dataset.y_test)
        row["test_loss"] = loss
        for name, value in metrics.items():
            row[f"test_{name}"] = value
    best_model, best_config = trained[best_row["family"], best_row["experiment"]]

    summary = pd.DataFrame(rows)
    summary.to_csv(result_dir / "summary.csv", index=False)
    tuning_frame = pd.DataFrame(tuning_rows)
    tuning_frame.to_csv(result_dir / "tuning.csv", index=False)
    _write_json(result_dir / "histories.json", histories)

    for family in FAMILIES:
        plot_tuning(tuning_frame[tuning_frame["family"] == family], family, image_dir)
        plot_learning_curves(family, histories[family], image_dir)
        plot_complexity(summary[summary["family"] == family], family, image_dir)
    plot_family_comparison(summary, baseline, image_dir)
    plot_confusion(dataset.y_test, predict_logits(best_model, dataset.X_test), dataset.class_names, image_dir)
    save_model(best_model, best_config, result_dir / "best_model.npz")
    _write_json(result_dir / "best_model.json", best_row)
    print("\nБазовая конфигурация по validation\n", pd.Series(best_row).to_string(), flush=True)
    save_purchase_results(dataset, tuning_data, args, result_dir, image_dir)


def parse_args():
    parser = argparse.ArgumentParser(description="Запуск всех экспериментов лабораторной")
    parser.add_argument("--uci-dataset-id", type=int)
    parser.add_argument("--cache-path", required=True)
    parser.add_argument("--target-column", required=True)
    parser.add_argument("--label-names", type=json.loads)
    parser.add_argument("--numeric-features", nargs="+", required=True)
    parser.add_argument("--categorical-features", nargs="+", required=True)
    parser.add_argument("--test-size", type=float, required=True)
    parser.add_argument("--result-dir", default="results")
    parser.add_argument("--image-dir", default="images")
    parser.add_argument("--random-state", type=int, required=True)
    parser.add_argument("--tuning-samples", type=int, default=12000)
    parser.add_argument("--tuning-epochs", type=int, default=12)
    parser.add_argument("--epochs", type=int, default=40)
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())

