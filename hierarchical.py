"""
hierarchical.py

Defines the Two-Stage Hierarchical Classifier class.
Shared between training, model persistence, and the FastAPI backend.
"""

import numpy as np
import pandas as pd

CLASSES_4 = np.array(["Basal", "Her2", "LumA", "LumB"])


class HierarchicalClassifier:
    """
    Two-Stage Hierarchical Classifier implementing standard scikit-learn API:
      - Stage 1: Predicts Basal vs Her2 vs Luminal
      - Stage 2: Predicts Luminal A vs Luminal B
    Uses the Law of Total Probability to output full 4-class calibrated probabilities:
      P(LumA | X) = P(Luminal | X) * P(LumA | Luminal, X)
      P(LumB | X) = P(Luminal | X) * P(LumB | Luminal, X)
    """

    def __init__(self, stage1_model, stage2_model):
        self.stage1_model = stage1_model
        self.stage2_model = stage2_model
        self.classes_ = CLASSES_4
        self.stage1_classes_ = list(stage1_model.classes_)
        self.stage2_classes_ = list(stage2_model.classes_)
        self.feature_names_in_ = stage1_model.feature_names_in_

    def _prepare_df(self, X):
        if isinstance(X, pd.DataFrame):
            return X.reindex(columns=self.feature_names_in_, fill_value=0.0)
        elif hasattr(X, "columns"):
            return pd.DataFrame(X).reindex(columns=self.feature_names_in_, fill_value=0.0)
        else:
            return pd.DataFrame(X, columns=self.feature_names_in_)

    def predict_proba(self, X):
        X_df = self._prepare_df(X)
        p_s1 = self.stage1_model.predict_proba(X_df)
        p_s2 = self.stage2_model.predict_proba(X_df)

        idx_basal = self.stage1_classes_.index("Basal")
        idx_her2 = self.stage1_classes_.index("Her2")
        idx_lum = self.stage1_classes_.index("Luminal")

        idx_luma = self.stage2_classes_.index("LumA")
        idx_lumb = self.stage2_classes_.index("LumB")

        n_samples = len(X_df)
        probs = np.zeros((n_samples, 4), dtype=np.float64)
        probs[:, 0] = p_s1[:, idx_basal]
        probs[:, 1] = p_s1[:, idx_her2]
        probs[:, 2] = p_s1[:, idx_lum] * p_s2[:, idx_luma]
        probs[:, 3] = p_s1[:, idx_lum] * p_s2[:, idx_lumb]

        row_sums = probs.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1.0
        return probs / row_sums

    def predict(self, X):
        probs = self.predict_proba(X)
        return self.classes_[np.argmax(probs, axis=1)]
