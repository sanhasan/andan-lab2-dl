from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from ucimlrepo import fetch_ucirepo


class DatasetBundle:
    def __init__(
        self,
        X_train,
        X_test,
        y_train,
        y_test,
        feature_names,
        class_names,
        raw_shape,
        missing_by_column,
        class_counts,
        preprocessor,
    ):
        self.X_train = X_train
        self.X_test = X_test
        self.y_train = y_train
        self.y_test = y_test
        self.feature_names = feature_names
        self.class_names = class_names
        self.raw_shape = raw_shape
        self.missing_by_column = missing_by_column
        self.class_counts = class_counts
        self.preprocessor = preprocessor

    @property
    def input_features(self):
        return self.X_train.shape[1]

    @property
    def classes(self):
        return len(self.class_names)


def _load_csv(cache_path, uci_dataset_id):
    path = Path(cache_path)
    if path.exists() or uci_dataset_id is None:
        return pd.read_csv(path)

    table = fetch_ucirepo(id=uci_dataset_id).data.original
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False)
    return table


def _prepare_columns(table, target_column, numeric_features, categorical_features):
    feature_columns = list(numeric_features) + list(categorical_features)
    features = table.drop(columns=target_column)[feature_columns].copy()

    missing_tokens = ["?", "", "NA", "N/A", "nan", "None"]
    target = table[target_column].replace(missing_tokens, np.nan)
    known_target = target.notna()
    for column in categorical_features:
        values = features[column].replace(missing_tokens, np.nan).astype(object)
        features[column] = values.where(values.notna(), np.nan)
    for column in numeric_features:
        features[column] = pd.to_numeric(features[column].replace(missing_tokens, np.nan))
    return features.loc[known_target], target.loc[known_target]


def _encode_target(target, label_names):
    encoder = LabelEncoder()
    labels = encoder.fit_transform(target)
    class_names = [str(value) for value in encoder.classes_]
    if label_names is not None:
        class_names = [label_names.get(name, name) for name in class_names]
    return labels, class_names


def load_and_prepare_dataset(
    *, cache_path, target_column, numeric_features, categorical_features,
    test_size, random_state, uci_dataset_id=None, label_names=None,
):
    table = _load_csv(cache_path, uci_dataset_id)
    features, target = _prepare_columns(
        table, target_column, numeric_features, categorical_features
    )
    labels, class_names = _encode_target(target, label_names)
    label_counts = np.bincount(labels).tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        features, labels, test_size=test_size,
        random_state=random_state, stratify=labels,
    )
    train_encoded, test_encoded, preprocessor = _fit_preprocessor(
        X_train, X_test, numeric_features, categorical_features
    )
    missing_counts = features.isna().sum()

    return DatasetBundle(
        X_train=train_encoded,
        X_test=test_encoded,
        y_train=y_train,
        y_test=y_test,
        feature_names=preprocessor.get_feature_names_out().tolist(),
        class_names=class_names,
        raw_shape=features.shape,
        missing_by_column=missing_counts[missing_counts > 0].to_dict(),
        class_counts=dict(zip(class_names, label_counts)),
        preprocessor=preprocessor,
    )


def _fit_preprocessor(train, test, numeric_features, categorical_features):
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    preprocessor = ColumnTransformer([
        ("numeric", numeric, numeric_features),
        ("categorical", categorical, categorical_features),
    ])

    train_encoded = preprocessor.fit_transform(train)
    test_encoded = preprocessor.transform(test)
    return train_encoded, test_encoded, preprocessor

