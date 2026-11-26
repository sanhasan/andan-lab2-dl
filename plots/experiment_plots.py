import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, confusion_matrix, f1_score


FAMILY_TITLES = {"dense": "Dense", "rbf": "RBF", "hybrid": "Hybrid"}
TRAIN_METRICS = {
    "loss": ("train_loss", "Перекрёстная энтропия"),
    "accuracy": ("train_accuracy", "Accuracy"),
    "macro_f1": ("train_macro_f1", "Macro-F1"),
}
VARIANTS = {
    "residual": "Residual",
    "batch_norm": "BatchNorm",
    "dropout": "Dropout",
    "all_regularizers": "Все три",
}


def _label(name):
    if name.startswith("depth_"):
        return f"{int(name.split('_')[1]) - 1} скрытых"
    return VARIANTS[name]


def _save(figure, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(figure)


def plot_class_distribution(class_counts, path):
    figure, axis = plt.subplots(figsize=(8, 5))
    names = list(class_counts)
    values = list(class_counts.values())
    total = sum(values)
    bars = axis.bar(names, values, color=["#4675a8", "#cf6c3d"], width=0.58)
    labels = []
    for value in values:
        labels.append(f"{value:,} ({value / total:.1%})".replace(",", " "))
    axis.bar_label(bars, labels=labels, padding=6)
    axis.set_ylim(0, max(values) * 1.15)
    axis.set(ylabel="Число сессий", title="Распределение классов")
    axis.grid(axis="y", alpha=0.2)
    _save(figure, path)


def plot_test_baseline(dataset, image_dir):
    majority_class = np.bincount(dataset.y_train).argmax()
    predictions = np.full_like(dataset.y_test, majority_class)
    scores = [
        ("accuracy", "Accuracy", accuracy_score(dataset.y_test, predictions)),
        ("macro_f1", "Macro-F1", f1_score(dataset.y_test, predictions, average="macro")),
    ]
    for metric, label, score in scores:
        figure, axis = plt.subplots(figsize=(8, 3))
        bars = axis.barh([dataset.class_names[majority_class]], [score], color="#4675a8", height=0.45)
        axis.bar_label(bars, labels=[f"{score:.4f}"], padding=6)
        axis.set(xlim=(0, 1.06), xlabel=label, title=f"Бэйзлайн на test — {label}")
        axis.grid(axis="x", alpha=0.2)
        _save(figure, image_dir / f"baseline_test_{metric}.png")


def plot_learning_curves(family, histories, image_dir):
    for metric, (key, label) in TRAIN_METRICS.items():
        figure, axis = plt.subplots(figsize=(9, 5))
        for name, history in histories.items():
            values = history[key]
            axis.plot(range(1, len(values) + 1), values, label=_label(name))
        axis.set(xlabel="Эпоха", ylabel=label, title=f"{FAMILY_TITLES[family]} — {label} на train")
        axis.grid(alpha=0.2)
        axis.legend(ncol=2)
        _save(figure, image_dir / f"{family}_train_{metric}.png")


def plot_complexity(rows, family, image_dir):
    depth = rows[rows["experiment"].str.startswith("depth_")].sort_values("transform_count")
    figure, axis = plt.subplots(figsize=(8, 5))
    axis.plot(depth["transform_count"], depth["test_macro_f1"], marker="o")
    axis.set_xticks(depth["transform_count"])
    axis.set(
        xlabel="Число преобразований с учётом выхода", ylabel="Test macro-F1",
        title=f"{FAMILY_TITLES[family]} — качество и глубина",
    )
    axis.grid(alpha=0.2)
    _save(figure, image_dir / f"{family}_test_by_depth.png")

    figure, axis = plt.subplots(figsize=(9, 5))
    markers = ("o", "s", "^", "D", "v", "P", "X")
    for marker, (_, row) in zip(markers, rows.iterrows()):
        axis.scatter(
            row["parameter_count"], row["test_macro_f1"], marker=marker,
            s=70, label=_label(row["experiment"]),
        )
    axis.set(
        xlabel="Число обучаемых параметров", ylabel="Test macro-F1",
        title=f"{FAMILY_TITLES[family]} — качество и параметры",
    )
    axis.grid(alpha=0.2)
    axis.legend(ncol=2)
    _save(figure, image_dir / f"{family}_test_by_parameters.png")



def plot_tuning(rows, family, image_dir):
    base = rows[rows["experiment"].str.startswith("depth_")]
    figure, axis = plt.subplots(figsize=(9, 5))
    for (activation, width, rate), group in base.groupby(["activation", "width", "learning_rate"]):
        group = group.sort_values("hidden_layers")
        label = activation
        if family == "rbf":
            label = f"{activation}, {width} центров, lr={rate:g}"
        axis.plot(group["hidden_layers"], group["val_macro_f1"], marker="o", label=label)
    axis.set_xticks(sorted(base["hidden_layers"].unique()))
    axis.set(
        xlabel="Число скрытых слоёв", ylabel="Validation macro-F1",
        title=f"{FAMILY_TITLES[family]} — подбор активации",
    )
    axis.grid(alpha=0.2)
    axis.legend(ncol=2)
    _save(figure, image_dir / f"{family}_activation_tuning.png")


def plot_family_comparison(summary, baselines, image_dir):
    ranked = summary.sort_values(["val_macro_f1", "val_loss"], ascending=[False, True])
    best = ranked.drop_duplicates("family").sort_values("family")
    for metric, label in [("macro_f1", "Macro-F1"), ("accuracy", "Accuracy")]:
        figure, axis = plt.subplots(figsize=(8, 5))
        bars = axis.bar(best["family"], best[f"test_{metric}"], color=["C0", "C1", "C2"])
        axis.bar_label(bars, fmt="%.3f", padding=4)
        axis.axhline(baselines[metric], linestyle="--", color="#555555", label="Бэйзлайн")
        axis.set(ylim=(0, 1.06), ylabel=label, title=f"{label} на test по семействам")
        axis.legend()
        axis.grid(axis="y", alpha=0.2)
        _save(figure, image_dir / f"family_test_{metric}.png")


def plot_confusion(y_true, logits, class_names, image_dir):
    predictions = np.argmax(logits, axis=1)
    labels = list(range(len(class_names)))
    for mode, normalization, title, value_format in [
        ("counts", None, "Число сессий", "d"),
        ("rates", "true", "Доли по истинным классам", ".3f"),
    ]:
        matrix = confusion_matrix(y_true, predictions, labels=labels, normalize=normalization)
        figure, axis = plt.subplots(figsize=(7, 5))
        ConfusionMatrixDisplay(matrix, display_labels=class_names).plot(
            ax=axis, cmap="Blues", values_format=value_format, colorbar=False,
        )
        axis.set(title=title, xlabel="Предсказанный класс", ylabel="Истинный класс")
        _save(figure, image_dir / f"best_confusion_{mode}.png")
