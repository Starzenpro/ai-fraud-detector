import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.metrics import precision_recall_curve, average_precision_score
from imblearn.over_sampling import SMOTE
import joblib
import os
from datetime import datetime

# Add the parent directory to path so we can import our modules
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from app.models.feature_engineering import FeatureEngineer
from app.utils.data_generator import TransactionDataGenerator

class FraudDetectionTrainer:
    """
    Train and evaluate fraud detection model
    """
    
    def __init__(self):
        self.feature_engineer = FeatureEngineer()
        self.model = None
        self.feature_importance = None
        
    def load_data(self, filepath=None):
        """Load transaction data"""
        if filepath and os.path.exists(filepath):
            print(f"📂 Loading data from {filepath}")
            df = pd.read_csv(filepath)
            # Convert timestamp back to datetime
            df['timestamp'] = pd.to_datetime(df['timestamp'])
        else:
            # Generate synthetic data
            print("🔄 Generating synthetic transaction data...")
            generator = TransactionDataGenerator()
            df = generator.generate_transactions(50000, fraud_rate=0.03)
            
            # Save for later use
            os.makedirs('data/raw', exist_ok=True)
            df.to_csv('data/raw/transactions.csv', index=False)
            print("✅ Saved generated data to data/raw/transactions.csv")
        
        return df
    
    def prepare_data(self, df):
        """Prepare features and labels"""
        print("🔧 Engineering features...")
        X, y = self.feature_engineer.create_features(df, is_training=True)
        print(f"✅ Created {X.shape[1]} features")
        return X, y
    
    def train(self, X, y, test_size=0.2, use_smote=True):
        """
        Train Random Forest model with optional SMOTE for imbalanced data
        """
        print("📊 Splitting data...")
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y
        )
        
        print(f"Training set: {X_train.shape}, Test set: {X_test.shape}")
        print(f"Fraud rate in training: {y_train.mean():.2%}")
        
        # Handle class imbalance with SMOTE
        if use_smote:
            print("🔄 Applying SMOTE to balance classes...")
            smote = SMOTE(random_state=42)
            X_train, y_train = smote.fit_resample(X_train, y_train)
            print(f"After SMOTE - Training set: {X_train.shape}")
            print(f"Fraud cases after SMOTE: {sum(y_train)}")
        
        # Train Random Forest
        print("🌲 Training Random Forest model...")
        self.model = RandomForestClassifier(
            n_estimators=100,
            max_depth=20,
            min_samples_split=50,
            min_samples_leaf=20,
            random_state=42,
            n_jobs=-1,
            class_weight='balanced'  # Handle imbalance
        )
        
        # Train
        self.model.fit(X_train, y_train)
        print("✅ Model training complete!")
        
        # Evaluate
        print("\n📊 Evaluating model...")
        train_score = self.model.score(X_train, y_train)
        test_score = self.model.score(X_test, y_test)
        
        # Predictions for metrics
        y_pred = self.model.predict(X_test)
        y_pred_proba = self.model.predict_proba(X_test)[:, 1]
        
        # Calculate metrics
        auc_roc = roc_auc_score(y_test, y_pred_proba)
        avg_precision = average_precision_score(y_test, y_pred_proba)
        
        print(f"\n📈 Model Performance:")
        print(f"Train Accuracy: {train_score:.4f}")
        print(f"Test Accuracy: {test_score:.4f}")
        print(f"AUC-ROC: {auc_roc:.4f}")
        print(f"Average Precision: {avg_precision:.4f}")
        
        print(f"\n📋 Classification Report:")
        print(classification_report(y_test, y_pred, target_names=['Normal', 'Fraud']))
        
        # Get feature importance
        self.feature_importance = pd.DataFrame({
            'feature': X.columns,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        print(f"\n🔥 Top 10 Important Features:")
        print(self.feature_importance.head(10))
        
        return self.model
    
    def save_model(self, filepath='data/models/fraud_model.pkl'):
        """Save trained model"""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        model_artifacts = {
            'model': self.model,
            'feature_engineer': self.feature_engineer,
            'feature_importance': self.feature_importance,
            'feature_columns': self.feature_engineer.feature_columns
        }
        
        joblib.dump(model_artifacts, filepath)
        print(f"💾 Model saved to {filepath}")
        return filepath
    
    def load_model(self, filepath='data/models/fraud_model.pkl'):
        """Load trained model"""
        print(f"📂 Loading model from {filepath}")
        saved = joblib.load(filepath)
        self.model = saved['model']
        self.feature_engineer = saved['feature_engineer']
        self.feature_importance = saved['feature_importance']
        print("✅ Model loaded successfully!")
        return self

# Train model if run directly
if __name__ == "__main__":
    print("=" * 60)
    print("🚀 FRAUD DETECTION MODEL TRAINING")
    print("=" * 60)
    
    trainer = FraudDetectionTrainer()
    
    # Load data
    df = trainer.load_data()
    print(f"📊 Data shape: {df.shape}")
    print(f"💰 Fraud rate: {df['is_fraud'].mean():.2%}")
    
    # Prepare features
    X, y = trainer.prepare_data(df)
    
    # Train model
    trainer.train(X, y, use_smote=True)
    
    # Save model
    model_path = trainer.save_model()
    
    print("\n" + "=" * 60)
    print("✅ TRAINING COMPLETE!")
    print(f"📁 Model saved to: {model_path}")
    print("=" * 60)
