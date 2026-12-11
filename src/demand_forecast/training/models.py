"""모델 팩토리: Optuna trial 또는 고정 파라미터로 회귀 모델을 생성한다."""

from __future__ import annotations

from typing import Any

import optuna
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from sklearn.base import BaseEstimator, RegressorMixin
from xgboost import XGBRegressor


def suggest_params(name: str, trial: optuna.Trial) -> dict[str, Any]:
    if name == "xgboost":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 200, 1500),
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "learning_rate": trial.suggest_float("learning_rate", 1e-3, 0.3, log=True),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
        }
    if name == "lightgbm":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 200, 1500),
            "num_leaves": trial.suggest_int("num_leaves", 15, 255),
            "learning_rate": trial.suggest_float("learning_rate", 1e-3, 0.3, log=True),
            "min_child_samples": trial.suggest_int("min_child_samples", 5, 100),
            "feature_fraction": trial.suggest_float("feature_fraction", 0.5, 1.0),
        }
    if name == "catboost":
        return {
            "iterations": trial.suggest_int("iterations", 300, 1500),
            "depth": trial.suggest_int("depth", 4, 10),
            "learning_rate": trial.suggest_float("learning_rate", 1e-3, 0.3, log=True),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 10.0),
        }
    raise ValueError(f"튜닝 대상이 아닌 모델: {name}")


def build_model(name: str, params: dict[str, Any] | None = None, seed: int = 42) -> BaseEstimator:
    params = dict(params or {})
    if name == "xgboost":
        return XGBRegressor(random_state=seed, tree_method="hist", n_jobs=-1, **params)
    if name == "lightgbm":
        return LGBMRegressor(random_state=seed, verbose=-1, n_jobs=-1, **params)
    if name == "catboost":
        return CatBoostRegressor(random_seed=seed, verbose=0, **params)
    if name == "dnn":
        return KerasDNNRegressor(**params)
    raise ValueError(f"알 수 없는 모델: {name}")


class KerasDNNRegressor(BaseEstimator, RegressorMixin):
    """Keras DNN을 sklearn 인터페이스로 감싸 StackingRegressor/KFold에 그대로 투입한다."""

    def __init__(
        self,
        hidden_units: tuple[int, ...] = (256, 128, 64),
        dropout: float = 0.2,
        learning_rate: float = 1e-3,
        epochs: int = 300,
        batch_size: int = 32,
        patience: int = 30,
    ) -> None:
        self.hidden_units = hidden_units
        self.dropout = dropout
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.batch_size = batch_size
        self.patience = patience

    def _build(self, n_features: int):  # noqa: ANN202 - keras 타입은 지연 import
        from tensorflow import keras

        inputs = keras.Input(shape=(n_features,))
        x = inputs
        for units in self.hidden_units:
            x = keras.layers.Dense(units, activation="relu")(x)
            x = keras.layers.BatchNormalization()(x)
            x = keras.layers.Dropout(self.dropout)(x)
        outputs = keras.layers.Dense(1)(x)
        model = keras.Model(inputs, outputs)
        model.compile(optimizer=keras.optimizers.Adam(self.learning_rate), loss="mse")
        return model

    def fit(self, X, y):  # noqa: ANN001, ANN201
        from tensorflow import keras

        self.model_ = self._build(X.shape[1])
        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=self.patience, restore_best_weights=True
            ),
            keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=10),
        ]
        self.model_.fit(
            X,
            y,
            validation_split=0.2,
            epochs=self.epochs,
            batch_size=self.batch_size,
            callbacks=callbacks,
            verbose=0,
        )
        return self

    def predict(self, X):  # noqa: ANN001, ANN201
        return self.model_.predict(X, verbose=0).ravel()
