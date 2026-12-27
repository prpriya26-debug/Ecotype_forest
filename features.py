"""Shared forest survey schema and train-fitted numeric transformations."""
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from scipy.stats import skew

NUM = ["Elevation", "Aspect", "Slope", "Horizontal_Distance_To_Hydrology",
       "Vertical_Distance_To_Hydrology", "Horizontal_Distance_To_Roadways",
       "Hillshade_9am", "Hillshade_Noon", "Hillshade_3pm",
       "Horizontal_Distance_To_Fire_Points"]
CAT = ["Wilderness_Area", "Soil_Type"]
TARGET = "Cover_Type"


class TerrainTransformer(TransformerMixin, BaseEstimator):
    """Clip IQR outliers and use signed log only where it reduces strong skew."""

    def fit(self, X, y=None):
        low, high = np.percentile(X, [25, 75], axis=0)
        margin = 1.5 * (high - low)
        self.lower_ = np.where(margin > 0, low - margin, -np.inf)
        self.upper_ = np.where(margin > 0, high + margin, np.inf)
        self.outliers_ = ((X < self.lower_) | (X > self.upper_)).sum(axis=0)
        # Elevation tails describe real habitats. Count IQR flags but retain both tails.
        elevation = NUM.index("Elevation")
        self.lower_[elevation], self.upper_[elevation] = -np.inf, np.inf
        clipped = X.clip(self.lower_, self.upper_)
        initial = abs(skew(clipped))
        logged = abs(skew(self.signed_log(clipped)))
        self.log_ = (initial > 1) & (logged < initial)
        return self

    @staticmethod
    def signed_log(X):
        return np.sign(X) * np.log1p(abs(X))

    def transform(self, X):
        values = X.clip(self.lower_, self.upper_)
        return np.where(self.log_, self.signed_log(values), values)

    def get_feature_names_out(self, input_features):
        return np.asarray(input_features, dtype=object)
