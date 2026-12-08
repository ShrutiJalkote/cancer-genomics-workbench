"""Train and evaluate research classifiers on the same stratified holdout."""

from dataclasses import dataclass
from threading import Lock

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from torch import nn

LOGISTIC = "Logistic regression"
FOREST = "Random forest"
FUSION = "PyTorch fusion network"
CLASSIFIERS = (LOGISTIC, FOREST, FUSION)
TORCH_LOCK = Lock()


class FusionNetwork(nn.Module):
    def __init__(self, widths, classes):
        super().__init__()
        self.widths = widths
        self.encoders = nn.ModuleList(
            nn.Sequential(nn.Linear(width, 32), nn.ReLU(), nn.Linear(32, 16), nn.ReLU())
            for width in widths
        )
        self.head = nn.Sequential(nn.Linear(16 * len(widths), 32), nn.ReLU(), nn.Linear(32, classes))

    def forward(self, values):
        blocks = values.split(self.widths, dim=1)
        encoded = [encoder(block) for encoder, block in zip(self.encoders, blocks)]
        return self.head(torch.cat(encoded, dim=1))


@dataclass
class Experiment:
    metrics: pd.DataFrame
    classes: tuple
    features: tuple
    imputing: SimpleImputer
    scaling: StandardScaler
    estimators: dict
    holdout_ids: pd.Series
    holdout_labels: np.ndarray
    holdout_scores: dict
    loss: tuple
    train_count: int

    def predict(self, frame, method):
        values = transform(frame, self.features, self.imputing, self.scaling)
        return prediction_table(frame.sample_id, self.classes, scores(self.estimators[method], values))

    def holdout(self, method):
        result = prediction_table(self.holdout_ids, self.classes, self.holdout_scores[method])
        result.insert(1, "observed_label", np.asarray(self.classes)[self.holdout_labels])
        return result

    def confusion(self, method):
        predictions = self.holdout_scores[method].argmax(axis=1)
        matrix = confusion_matrix(self.holdout_labels, predictions, labels=range(len(self.classes)))
        return pd.DataFrame(matrix, index=self.classes, columns=self.classes)

    def feature_importance(self, method):
        estimator = self.estimators[method]
        importance = (estimator.feature_importances_ if method == FOREST
                      else np.abs(estimator.coef_).mean(axis=0))
        return pd.DataFrame({"Feature": self.features, "Importance": importance}).nlargest(
            12, "Importance"
        )


@dataclass
class TabularExperiment:
    """Classification result for arbitrary mixed-type CSV columns."""
    metrics: pd.DataFrame
    classes: tuple
    features: tuple
    transformer: ColumnTransformer
    estimators: dict
    holdout_ids: pd.Series
    holdout_labels: np.ndarray
    holdout_scores: dict
    loss: tuple
    train_count: int
    target: str
    id_column: str | None

    def _values(self, frame):
        values = self.transformer.transform(frame.loc[:, list(self.features)])
        if hasattr(values, "toarray"):
            values = values.toarray()
        return np.asarray(values, dtype=np.float32)

    def predict(self, frame, method):
        identifiers = frame[self.id_column] if self.id_column else pd.Series(
            np.arange(len(frame)), index=frame.index, name="row"
        )
        return prediction_table(identifiers, self.classes,
                                scores(self.estimators[method], self._values(frame)))

    def holdout(self, method):
        result = prediction_table(self.holdout_ids, self.classes, self.holdout_scores[method])
        result.insert(1, "observed_label", np.asarray(self.classes)[self.holdout_labels])
        return result

    def confusion(self, method):
        predictions = self.holdout_scores[method].argmax(axis=1)
        matrix = confusion_matrix(self.holdout_labels, predictions, labels=range(len(self.classes)))
        return pd.DataFrame(matrix, index=self.classes, columns=self.classes)

    def feature_importance(self, method):
        estimator = self.estimators[method]
        if method == FUSION:
            return pd.DataFrame({"Feature": ["Encoded input"], "Importance": [1.0]})
        values = estimator.feature_importances_ if method == FOREST else np.abs(estimator.coef_).mean(axis=0)
        names = self.transformer.get_feature_names_out()
        return pd.DataFrame({"Feature": names, "Importance": values}).nlargest(12, "Importance")


def transform(frame, features, imputer, scaler):
    values = scaler.transform(imputer.transform(frame.loc[:, list(features)]))
    if not np.isfinite(values).all():
        raise ValueError("The feature scale is too large. Check the units and preprocess the values.")
    # Cap extreme standardized values consistently for each estimator.
    return values.clip(-30, 30).astype(np.float32)


def prediction_table(ids, classes, probabilities):
    result = pd.DataFrame(probabilities, columns=[f"score_{label}" for label in classes])
    result.insert(0, "predicted_label", np.asarray(classes)[probabilities.argmax(axis=1)])
    result.insert(0, "sample_id", ids.to_numpy())
    return result


def scores(estimator, values):
    if isinstance(estimator, FusionNetwork):
        estimator.eval()
        with torch.inference_mode():
            return estimator(torch.from_numpy(values)).softmax(dim=1).numpy()
    return estimator.predict_proba(values)


def fit_network(values, labels, widths, class_count, epochs, seed):
    x = torch.from_numpy(values)
    y = torch.from_numpy(labels).long()
    counts = np.bincount(labels, minlength=class_count)
    weights = torch.tensor(len(labels) / (class_count * counts), dtype=torch.float32)
    losses = []
    with TORCH_LOCK, torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        net = FusionNetwork(widths, class_count)
        optimizer = torch.optim.AdamW(net.parameters(), lr=0.002)
        loss_fn = nn.CrossEntropyLoss(weight=weights)
        generator = torch.Generator().manual_seed(seed)
        for _ in range(epochs):
            for indices in torch.randperm(len(x), generator=generator).split(64):
                optimizer.zero_grad()
                loss = loss_fn(net(x[indices]), y[indices])
                loss.backward()
                optimizer.step()
            with torch.no_grad():
                losses.append(float(loss_fn(net(x), y)))
    return net.eval(), tuple(losses)


def train(frame, features, epochs=18, seed=2026):
    counts = frame.cancer_type.value_counts()
    if len(counts) < 2 or counts.min() < 5:
        raise ValueError("Training needs at least two cancer types with five samples each.")
    if not features:
        raise ValueError("Choose at least one modality with numeric feature columns.")
    encoder = LabelEncoder()
    labels = encoder.fit_transform(frame.cancer_type)
    train_rows, test_rows = train_test_split(
        np.arange(len(frame)), test_size=0.25, stratify=labels, random_state=seed
    )
    training = frame.iloc[train_rows]
    testing = frame.iloc[test_rows]
    features = tuple(sorted(column for column in features if training[column].nunique() > 1))
    if not features:
        raise ValueError("The selected features are constant or missing in the training split.")
    splits = pd.Series([name.partition("_")[0] for name in features]).value_counts(sort=False)
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    scaler.fit(imputer.fit_transform(training.loc[:, list(features)]))
    x_train = transform(training, features, imputer, scaler)
    x_test = transform(testing, features, imputer, scaler)
    y_train, y_test = labels[train_rows], labels[test_rows]

    estimators = {
        LOGISTIC: LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed),
        FOREST: RandomForestClassifier(
            n_estimators=150, min_samples_leaf=2, class_weight="balanced", random_state=seed,
        ),
    }
    for estimator in estimators.values():
        estimator.fit(x_train, y_train)
    estimators[FUSION], loss = fit_network(
        x_train, y_train, tuple(int(size) for size in splits), len(counts), epochs, seed,
    )
    probabilities = {name: scores(estimator, x_test) for name, estimator in estimators.items()}
    rows = []
    for name, values in probabilities.items():
        predictions = values.argmax(axis=1)
        rows.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, predictions),
            "Macro F1": f1_score(y_test, predictions, average="macro", zero_division=0),
            "Balanced accuracy": recall_score(y_test, predictions, average="macro", zero_division=0),
        })
    return Experiment(pd.DataFrame(rows), tuple(encoder.classes_), features, imputer, scaler,
                      estimators, testing.sample_id, y_test, probabilities, loss, len(training))


def train_tabular(frame, target, id_column=None, epochs=18, seed=2026):
    """Train on any CSV with a categorical or numeric target and mixed features."""
    if target not in frame.columns:
        raise ValueError("Choose a target column present in the uploaded CSV.")
    data = frame.dropna(subset=[target]).copy()
    if len(data) < 8:
        raise ValueError("Training needs at least eight labeled rows.")
    labels = data[target].astype(str).str.strip()
    if labels.eq("").any():
        raise ValueError("The target column contains empty labels.")
    counts = labels.value_counts()
    if len(counts) < 2 or counts.min() < 2:
        raise ValueError("The target needs at least two classes with two rows each.")
    features = [column for column in data.columns if column not in {target, id_column}]
    if not features:
        raise ValueError("Keep at least one feature column besides the target.")
    usable = []
    for column in features:
        if data[column].nunique(dropna=True) > 1:
            usable.append(column)
    if not usable:
        raise ValueError("All feature columns are constant or empty.")
    features = tuple(usable)
    numeric = [column for column in features if pd.api.types.is_numeric_dtype(data[column])]
    categorical = [column for column in features if column not in numeric]
    transformer = ColumnTransformer([
        ("numeric", Pipeline([("impute", SimpleImputer(strategy="median")),
                               ("scale", StandardScaler())]), numeric),
        ("categorical", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                                   ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]),
         categorical),
    ], remainder="drop")
    encoder = LabelEncoder()
    encoded_labels = encoder.fit_transform(labels)
    train_rows, test_rows = train_test_split(
        np.arange(len(data)), test_size=0.25, stratify=encoded_labels, random_state=seed
    )
    transformer.fit(data.iloc[train_rows].loc[:, list(features)])
    x_train = np.asarray(transformer.transform(data.iloc[train_rows].loc[:, list(features)]), dtype=np.float32)
    x_test = np.asarray(transformer.transform(data.iloc[test_rows].loc[:, list(features)]), dtype=np.float32)
    y_train, y_test = encoded_labels[train_rows], encoded_labels[test_rows]
    estimators = {
        LOGISTIC: LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed),
        FOREST: RandomForestClassifier(n_estimators=150, min_samples_leaf=2,
                                       class_weight="balanced", random_state=seed),
    }
    for estimator in estimators.values():
        estimator.fit(x_train, y_train)
    estimators[FUSION], loss = fit_network(x_train, y_train, (x_train.shape[1],),
                                           len(counts), epochs, seed)
    probabilities = {name: scores(estimator, x_test) for name, estimator in estimators.items()}
    rows = []
    for name, values in probabilities.items():
        predictions = values.argmax(axis=1)
        rows.append({"Model": name, "Accuracy": accuracy_score(y_test, predictions),
                     "Macro F1": f1_score(y_test, predictions, average="macro", zero_division=0),
                     "Balanced accuracy": recall_score(y_test, predictions, average="macro", zero_division=0)})
    if id_column and id_column in data:
        identifiers = data.iloc[test_rows][id_column].astype(str)
    else:
        identifiers = pd.Series([f"row-{index}" for index in data.iloc[test_rows].index],
                                index=data.iloc[test_rows].index)
    return TabularExperiment(pd.DataFrame(rows), tuple(encoder.classes_), features, transformer,
                              estimators, identifiers, y_test, probabilities, loss,
                              len(train_rows), target, id_column)
