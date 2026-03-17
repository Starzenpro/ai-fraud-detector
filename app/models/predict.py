import pandas as pd
import numpy as np
import joblib
import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

class FraudPredictor:
    """
    Serve fraud predictions using trained model
    """
    
    def __init__(self):
        self.model = None
        self.feature_engineer = None
        self.feature_importance = None
        self.feature_columns = None
        
    def load_model(self, model_path='data/models/fraud_model.pkl'):
        """Load trained model and feature engineer"""
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model not found at {model_path}")
        
        print(f"📂 Loading model from {model_path}")
        saved = joblib.load(model_path)
        self.model = saved['model']
        self.feature_engineer = saved['feature_engineer']
        self.feature_importance = saved['feature_importance']
        self.feature_columns = saved.get('feature_columns', self.feature_importance['feature'].tolist())
        
        print(f"✅ Model loaded successfully!")
        print(f"📊 Model type: {type(self.model).__name__}")
        print(f"🔢 Features: {len(self.feature_columns)}")
        
        return self
    
    def predict(self, df):
        """
        Predict fraud for new transactions
        Returns: (predictions, probabilities)
        """
        if self.model is None:
            raise ValueError("❌ Model not loaded. Call load_model() first.")
        
        # Make a copy to avoid modifying original
        df = df.copy()
        
        # Ensure timestamp is datetime
        if 'timestamp' in df.columns:
            df['timestamp'] = pd.to_datetime(df['timestamp'])
        
        # Engineer features
        X = self.feature_engineer.create_features(df, is_training=False)
        
        # Ensure all required columns exist
        for col in self.feature_columns:
            if col not in X.columns:
                X[col] = 0
        
        # Select only the columns the model expects
        X = X[self.feature_columns]
        
        # Predict
        predictions = self.model.predict(X)
        probabilities = self.model.predict_proba(X)[:, 1]
        
        return predictions, probabilities
    
    def predict_proba(self, df):
        """Get fraud probabilities only"""
        _, probabilities = self.predict(df)
        return probabilities
    
    def predict_single(self, transaction_dict):
        """
        Predict fraud for a single transaction (dict)
        """
        df = pd.DataFrame([transaction_dict])
        pred, proba = self.predict(df)
        return {
            'is_fraud': int(pred[0]),
            'probability': float(proba[0]),
            'risk_level': self._get_risk_level(proba[0])
        }
    
    def _get_risk_level(self, probability):
        """Convert probability to risk level"""
        if probability >= 0.8:
            return "HIGH"
        elif probability >= 0.5:
            return "MEDIUM"
        else:
            return "LOW"
    
    def get_feature_importance(self, top_n=10):
        """Get top N important features"""
        if self.feature_importance is not None:
            return self.feature_importance.head(top_n).to_dict('records')
        return None

# Quick test if run directly
if __name__ == "__main__":
    print("=" * 50)
    print("🔄 Testing Fraud Predictor")
    print("=" * 50)
    
    # Initialize predictor
    predictor = FraudPredictor()
    
    try:
        # Load model
        predictor.load_model()
        
        # Create a test transaction
        test_txn = {
            'transaction_id': 'TEST_001',
            'timestamp': '2024-01-01 12:00:00',
            'customer_id': 'CUST_123',
            'merchant_id': 'MERCH_456',
            'merchant_category': 'retail',
            'customer_type': 'regular',
            'amount': 100.50,
            'distance_from_home': 5.2,
            'distance_from_last_transaction': 2.1,
            'ratio_to_median_purchase_price': 1.2,
            'repeat_retailer': 1,
            'used_chip': 1,
            'used_pin_number': 1,
            'online_order': 0
        }
        
        # Make prediction
        result = predictor.predict_single(test_txn)
        
        print("\n📊 Test Transaction Result:")
        print(f"Transaction ID: {test_txn['transaction_id']}")
        print(f"Amount: ${test_txn['amount']}")
        print(f"Fraud Detected: {'🚨 YES' if result['is_fraud'] else '✅ NO'}")
        print(f"Probability: {result['probability']:.2%}")
        print(f"Risk Level: {result['risk_level']}")
        
        print("\n🔥 Top 5 Important Features:")
        importance = predictor.get_feature_importance(5)
        for i, feat in enumerate(importance, 1):
            print(f"{i}. {feat['feature']}: {feat['importance']:.4f}")
            
    except FileNotFoundError:
        print("❌ Model not found. Please run train.py first.")
    except Exception as e:
        print(f"❌ Error: {e}")
