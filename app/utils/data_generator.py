import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import random
import os

class TransactionDataGenerator:
    """
    Generate synthetic credit card transaction data with fraud patterns
    """
    
    def __init__(self, seed=42):
        np.random.seed(seed)
        random.seed(seed)
        
        # Customer segments
        self.customer_types = ['premium', 'regular', 'new']
        self.merchant_categories = [
            'retail', 'grocery', 'restaurant', 'travel', 
            'entertainment', 'utilities', 'healthcare', 'education'
        ]
        
    def generate_transactions(self, n_transactions=10000, fraud_rate=0.02):
        """
        Generate synthetic transaction data with fraud labels
        """
        start_date = datetime(2023, 1, 1)
        
        # Generate base data
        data = {
            'transaction_id': [f'TXN_{i:06d}' for i in range(n_transactions)],
            'timestamp': [
                start_date + timedelta(
                    days=random.randint(0, 365),
                    hours=random.randint(0, 23),
                    minutes=random.randint(0, 59)
                ) for _ in range(n_transactions)
            ],
            'customer_id': [f'CUST_{random.randint(1000, 9999)}' for _ in range(n_transactions)],
            'merchant_id': [f'MERCH_{random.randint(100, 999)}' for _ in range(n_transactions)],
            'merchant_category': [random.choice(self.merchant_categories) for _ in range(n_transactions)],
            'customer_type': [random.choice(self.customer_types) for _ in range(n_transactions)],
            'amount': np.random.exponential(100, n_transactions).round(2),
            'distance_from_home': np.random.exponential(50, n_transactions).round(2),
            'distance_from_last_transaction': np.random.exponential(30, n_transactions).round(2),
            'ratio_to_median_purchase_price': np.random.normal(1, 0.3, n_transactions).round(2),
            'repeat_retailer': np.random.choice([0, 1], n_transactions, p=[0.3, 0.7]),
            'used_chip': np.random.choice([0, 1], n_transactions, p=[0.4, 0.6]),
            'used_pin_number': np.random.choice([0, 1], n_transactions, p=[0.3, 0.7]),
            'online_order': np.random.choice([0, 1], n_transactions, p=[0.4, 0.6]),
        }
        
        df = pd.DataFrame(data)
        
        # Introduce fraud patterns
        df = self._inject_fraud_patterns(df, fraud_rate)
        
        return df
    
    def _inject_fraud_patterns(self, df, fraud_rate):
        """
        Inject realistic fraud patterns
        """
        n_fraud = int(len(df) * fraud_rate)
        fraud_indices = random.sample(range(len(df)), n_fraud)
        
        df['is_fraud'] = 0
        df.loc[fraud_indices, 'is_fraud'] = 1
        
        # Pattern 1: Large amounts for fraud
        df.loc[fraud_indices[:n_fraud//3], 'amount'] *= np.random.uniform(5, 10)
        
        # Pattern 2: Unusual locations (large distance from home)
        df.loc[fraud_indices[n_fraud//3:2*n_fraud//3], 'distance_from_home'] *= np.random.uniform(10, 20)
        
        # Pattern 3: Online orders with no chip
        df.loc[fraud_indices[2*n_fraud//3:], 'online_order'] = 1
        df.loc[fraud_indices[2*n_fraud//3:], 'used_chip'] = 0
        df.loc[fraud_indices[2*n_fraud//3:], 'used_pin_number'] = 0
        
        return df
    
    def save_data(self, df, filename='transactions.csv'):
        """Save data to CSV"""
        # Create directory if it doesn't exist
        os.makedirs('data/raw', exist_ok=True)
        filepath = f'data/raw/{filename}'
        df.to_csv(filepath, index=False)
        print(f"✅ Saved {len(df)} transactions to {filepath}")
        return filepath

# Generate sample data if run directly
if __name__ == "__main__":
    print("🔄 Generating synthetic transaction data...")
    generator = TransactionDataGenerator()
    df = generator.generate_transactions(50000, fraud_rate=0.03)
    filepath = generator.save_data(df)
    print(f"📊 Data shape: {df.shape}")
    print(f"💰 Fraud rate: {df['is_fraud'].mean():.2%}")
    print("\n📋 First 5 rows:")
    print(df.head())
