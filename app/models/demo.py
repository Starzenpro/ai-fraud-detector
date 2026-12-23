"""Local transaction-level baseline. No serialized model is required."""
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from app.utils.data_generator import TransactionDataGenerator

FIELDS = [
    "amount", "distance_from_home", "distance_from_last_transaction",
    "ratio_to_median_purchase_price", "repeat_retailer", "used_chip",
    "used_pin_number", "online_order",
]


class NumericFeatures:
    def create_features(self, frame, is_training=False):
        return frame[FIELDS]


def fit_demo(predictor):
    sample = TransactionDataGenerator(seed=42).generate_transactions(6000, fraud_rate=0.03)
    model = RandomForestClassifier(n_estimators=80, random_state=42, min_samples_leaf=3)
    model.fit(sample[FIELDS], sample["is_fraud"])
    predictor.feature_columns = FIELDS
    predictor.feature_engineer = NumericFeatures()
    predictor.feature_importance = pd.DataFrame({
        "feature": FIELDS, "importance": model.feature_importances_,
    }).sort_values("importance", ascending=False)
    predictor.model = model
