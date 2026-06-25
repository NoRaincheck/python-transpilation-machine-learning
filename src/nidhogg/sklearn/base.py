from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..ndlib import NdArray


class BaseEstimator:
    def __init__(self) -> None:
        pass


class ClassifierMixin(BaseEstimator):
    def score(self, X: "NdArray", y: "NdArray") -> float:
        from ..ndlib import array, mean

        predictions = self.predict(X)
        correct = 0.0
        n = int(predictions.shape[0])
        for i in range(n):
            if float(predictions.data.flat[i]) == float(y.data.flat[i]):
                correct += 1.0
        return correct / float(n)


class RegressorMixin(BaseEstimator):
    def score(self, X: "NdArray", y: "NdArray") -> float:
        from ..metrics import r2_score

        predictions = self.predict(X)
        return r2_score(y, predictions)
