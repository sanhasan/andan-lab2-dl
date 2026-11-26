from IPython.display import Image, display

from plots.experiment_plots import TRAIN_METRICS, plot_class_distribution, plot_test_baseline


def show_plots(image_dir, *filenames):
    for filename in filenames:
        display(Image(filename=str(image_dir / filename)))


def show_class_distribution(class_counts, image_dir):
    plot_class_distribution(class_counts, image_dir / "class_distribution.png")
    show_plots(image_dir, "class_distribution.png")


def show_test_baseline(dataset, image_dir):
    plot_test_baseline(dataset, image_dir)
    show_plots(image_dir, "baseline_test_accuracy.png", "baseline_test_macro_f1.png")


def show_family_plots(image_dir, family):
    show_plots(image_dir, f"{family}_activation_tuning.png")
    for metric in TRAIN_METRICS:
        show_plots(image_dir, f"{family}_train_{metric}.png")
    show_plots(image_dir, f"{family}_test_by_depth.png", f"{family}_test_by_parameters.png")


def show_summary_plots(image_dir):
    show_plots(
        image_dir, "family_test_macro_f1.png", "family_test_accuracy.png",
        "best_confusion_counts.png", "best_confusion_rates.png",
    )
