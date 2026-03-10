from pathlib import Path
import json

import numpy as np
import pandas as pd
from joblib import dump
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.metrics import precision_recall_curve

import matplotlib.pyplot as plt


DATA_ZIP_PATH = Path("../../data/processed/fraud-dataset-processed.csv")
MODEL_OUT = Path("models/logreg_v1.joblib")
METRICS_OUT = Path("reports/logreg_v1_metrics.json")

metrics: dict | None = None


class LogisticRegressionTrainer:

    def __init__(
        self,
        data_path: Path = DATA_ZIP_PATH,
        model_out: Path = MODEL_OUT,
        metrics_out: Path = METRICS_OUT, 
        test_size: float = 0.2,
        random_state: int = 42,
        required_columns: list[str] = [
            "Time",
            "Amount",
            *[f"V{i}" for i in range(1, 29)]
        ]
    ) -> None:
        
        self.data_path = data_path
        self.model_out = model_out
        self.metrics_out = metrics_out
        self.test_size = test_size
        self.random_state = random_state
        self.pipeline = self.create_pipeline()
        self.metrics: dict | None = None
        self.required_columns = required_columns


    def load_csv(self, csv_path: Path | None = None) -> pd.DataFrame:
        csv_path = csv_path or self.data_path
        if not csv_path.exists():
            raise FileNotFoundError(f"csv not found: {csv_path.resolve()}")

        try:
            return pd.read_csv(csv_path)
        except Exception as exc:
            raise RuntimeError(f"failed to load csv: {csv_path.resolve()}") from exc
        
    def remove_columns(self, df: pd.DataFrame, columns_to_remove: list[str]) -> pd.DataFrame:
        df.drop(columns=columns_to_remove, inplace=True)
        return df


    def stratified_split(self, X: pd.DataFrame, y: pd.Series, test_size: float, random_state: int) -> tuple[pd.DataFrame, pd.DataFrame]:
        return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)


    def validate_required_columns_in_df(self, df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
        missing_cols = [col for col in self.required_columns if col not in df.columns]

        if missing_cols:
            raise ValueError(f"Missing columns: {missing_cols}")
        return df[self.required_columns], df["Class"]


    def add_feature_log_amount(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df["log_amount"] = np.log1p(df["Amount"])
        return df


    @staticmethod
    def recall_at_k(y_true: np.ndarray, y_score: np.ndarray, k_frac: float) -> float:
        n_samples = len(y_true)
        k = int(n_samples * k_frac)
        sorted_indices = np.argsort(y_score)[::-1]
        top_k_indices = sorted_indices[:k]
        return np.sum(y_true[top_k_indices]) / np.sum(y_true)


    def create_pipeline(self) -> Pipeline:
        pipeline = Pipeline([
                ("scaler", StandardScaler()),
                ("model",LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42))
                            ])
        
        return pipeline


    def avaliate_PR_AUC(self, X_val: pd.DataFrame, y_val: pd.Series, y_scores: np.ndarray, pipeline: Pipeline | None = None,) -> float:
        pipeline = pipeline or self.pipeline
        pipeline.predict_proba(X_val)[:, 1]
        pr_auc = average_precision_score(y_val, y_scores)

        return pr_auc


    def train_model(self, X_train: pd.DataFrame, y_train: pd.Series) -> None:
        self.pipeline.fit(X_train, y_train)


    def save_model_and_metrics(self, pipeline: Pipeline, metrics_dict: dict, model_out: Path | None = None, metrics_out: Path | None = None) -> None:
        model_path = model_out or self.model_out
        metrics_path = metrics_out or self.metrics_out

        model_path.parent.mkdir(parents=True, exist_ok=True)
        metrics_path.parent.mkdir(parents=True, exist_ok=True)

        dump(pipeline, model_path)
        with open(metrics_path, "w") as f:
            json.dump(metrics_dict, f, indent=4)


    def build_metrics(self, pr_auc: float, recall_005: float, recall_01: float, recall_05: float, train_size: int, val_size: int) -> dict:
        metrics_dict = {
            "model_name": "logreg_v1",
            "pr_auc": float(pr_auc),
            "recall_at_0_5pct": float(recall_005),
            "recall_at_1pct": float(recall_01),
            "recall_at_5pct": float(recall_05),
            "train_size": int(train_size),
            "val_size": int(val_size),
            "random_state": self.random_state
        }
        return metrics_dict


    def run(self) -> None:
        df = self.load_csv(self.data_path)
        df = self.remove_columns(df, columns_to_remove=["amount_bin", "time_bin"])
        df = self.add_feature_log_amount(df)

        X, y = self.validate_required_columns_in_df(df) 

        X_train, X_temp, y_train, y_temp = self.stratified_split(
            X, y, test_size=0.3, random_state=self.random_state
        )

        X_val, X_test, y_val, y_test = self.stratified_split(
            X_temp, y_temp, test_size=0.5, random_state=self.random_state
        )

        self.train_model(X_train, y_train)
        y_scores = self.pipeline.predict_proba(X_val)[:, 1]

        pr_auc = self.avaliate_PR_AUC(X_val, y_val, y_scores)
        recall_005 = self.recall_at_k(y_val.to_numpy(), y_scores, 0.005)
        recall_01 = self.recall_at_k(y_val.to_numpy(), y_scores, 0.01)
        recall_05 = self.recall_at_k(y_val.to_numpy(), y_scores, 0.05)

        self.metrics = self.build_metrics(
            pr_auc, recall_005, recall_01, recall_05, len(X_train), len(X_val)
        )

        self.plot_precision_recall_curve(y_val, y_scores)

        self.save_model_and_metrics(self.pipeline, self.metrics)


def main() -> None:
    trainer = LogisticRegressionTrainer()
    trainer.run()
    global metrics
    metrics = trainer.metrics


if __name__ == "__main__":
    main()
