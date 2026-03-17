import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
import warnings
warnings.filterwarnings('ignore')

class FeatureEngineer:
    """
    Create features for fraud detection from raw transaction data
    """
    
    def __init__(self):
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.feature_columns = None
        
    def create_features(self, df, is_training=True):
        """
        Main feature engineering function
        """
        df = df.copy()
        
        # Convert timestamp to datetime if it's string
        if 'timestamp' in df.columns and df['timestamp'].dtype == 'object':
            df['timestamp'] = pd.to_datetime(df['timestamp'])
        
        # Time-based features
        df = self._create_time_features(df)
        
        # Transaction patterns per customer
        df = self._create_customer_features(df, is_training)
        
        # Merchant features
        df = self._create_merchant_features(df, is_training)
        
        # Velocity features (transaction frequency)
        df = self._create_velocity_features(df, is_training)
        
        # Amount-based features
        df = self._create_amount_features(df)
        
        # Location anomalies
        df = self._create_location_features(df)
        
        # Encode categorical variables
        df = self._encode_categorical(df, is_training)
        
        # Select final features for model
        self.feature_columns = self._get_feature_columns()
        
        # Ensure all required columns exist
        for col in self.feature_columns:
            if col not in df.columns:
                df[col] = 0
        
        if is_training:
            # Separate features and target
            X = df[self.feature_columns]
            y = df['is_fraud']
            
            # Scale features
            X_scaled = pd.DataFrame(
                self.scaler.fit_transform(X),
                columns=X.columns,
                index=X.index
            )
            
            return X_scaled, y
        else:
            X = df[self.feature_columns]
            X_scaled = pd.DataFrame(
                self.scaler.transform(X),
                columns=X.columns,
                index=X.index
            )
            return X_scaled
    
    def _create_time_features(self, df):
        """Extract time-based features"""
        df['hour_of_day'] = df['timestamp'].dt.hour
        df['day_of_week'] = df['timestamp'].dt.dayofweek
        df['day_of_month'] = df['timestamp'].dt.day
        df['month'] = df['timestamp'].dt.month
        df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
        df['is_night'] = ((df['hour_of_day'] >= 22) | (df['hour_of_day'] <= 5)).astype(int)
        
        return df
    
    def _create_customer_features(self, df, is_training):
        """Create customer-level aggregations"""
        # Sort by timestamp for each customer
        df = df.sort_values(['customer_id', 'timestamp'])
        
        # Customer transaction history
        df['customer_avg_amount'] = df.groupby('customer_id')['amount'].transform('mean')
        df['customer_std_amount'] = df.groupby('customer_id')['amount'].transform('std').fillna(1)
        df['customer_transaction_count'] = df.groupby('customer_id')['amount'].transform('count')
        
        # Amount deviation from customer average
        df['amount_deviation'] = (df['amount'] - df['customer_avg_amount']) / df['customer_std_amount'].clip(lower=0.01)
        
        # Time since last transaction (in hours) for same customer
        df['prev_transaction_time'] = df.groupby('customer_id')['timestamp'].shift(1)
        df['hours_since_last_transaction'] = (df['timestamp'] - df['prev_transaction_time']).dt.total_seconds() / 3600
        df['hours_since_last_transaction'] = df['hours_since_last_transaction'].fillna(24)  # Default for first transaction
        
        return df
    
    def _create_merchant_features(self, df, is_training):
        """Create merchant-level features"""
        # Merchant statistics
        df['merchant_avg_amount'] = df.groupby('merchant_id')['amount'].transform('mean')
        df['merchant_transaction_count'] = df.groupby('merchant_id')['amount'].transform('count')
        
        # Category statistics
        df['category_avg_amount'] = df.groupby('merchant_category')['amount'].transform('mean')
        
        return df
    
    def _create_velocity_features(self, df, is_training):
        """Create transaction velocity features"""
        # For simplicity in this version, we'll create basic velocity features
        df['transaction_hourly_count'] = df.groupby('customer_id')['timestamp'].transform(
            lambda x: x.diff().dt.total_seconds().lt(3600).cumsum()
        )
        
        df['transaction_daily_count'] = df.groupby('customer_id')['timestamp'].transform(
            lambda x: x.diff().dt.total_seconds().lt(86400).cumsum()
        )
        
        return df
    
    def _create_amount_features(self, df):
        """Create amount-based features"""
        # Amount ratios
        df['amount_to_avg_ratio'] = df['amount'] / df['customer_avg_amount'].clip(lower=0.01)
        df['amount_to_merchant_avg'] = df['amount'] / df['merchant_avg_amount'].clip(lower=0.01)
        
        # High amount flags
        amount_95 = df['amount'].quantile(0.95)
        amount_99 = df['amount'].quantile(0.99)
        df['is_high_amount'] = (df['amount'] > amount_95).astype(int)
        df['is_very_high_amount'] = (df['amount'] > amount_99).astype(int)
        
        return df
    
    def _create_location_features(self, df):
        """Create location-based features"""
        # Distance anomalies
        df['distance_ratio'] = df['distance_from_home'] / df['distance_from_last_transaction'].clip(lower=1)
        distance_95 = df['distance_from_home'].quantile(0.95)
        df['is_unusual_distance'] = (df['distance_from_home'] > distance_95).astype(int)
        
        return df
    
    def _encode_categorical(self, df, is_training):
        """Encode categorical variables"""
        categorical_cols = [
            'merchant_category', 'customer_type'
        ]
        
        for col in categorical_cols:
            if col in df.columns:
                if is_training:
                    self.label_encoders[col] = LabelEncoder()
                    df[f'{col}_encoded'] = self.label_encoders[col].fit_transform(df[col].astype(str))
                else:
                    df[f'{col}_encoded'] = self.label_encoders[col].transform(df[col].astype(str))
        
        return df
    
    def _get_feature_columns(self):
        """Return list of feature columns for model"""
        return [
            'amount', 'distance_from_home', 'distance_from_last_transaction',
            'ratio_to_median_purchase_price', 'repeat_retailer', 'used_chip',
            'used_pin_number', 'online_order', 'hour_of_day',
            'day_of_week', 'month', 'is_weekend', 'is_night',
            'customer_avg_amount', 'customer_std_amount', 'customer_transaction_count',
            'amount_deviation', 'hours_since_last_transaction', 'merchant_avg_amount',
            'merchant_transaction_count', 'category_avg_amount', 'transaction_hourly_count',
            'transaction_daily_count', 'amount_to_avg_ratio', 'amount_to_merchant_avg',
            'is_high_amount', 'is_very_high_amount', 'distance_ratio', 'is_unusual_distance',
            'merchant_category_encoded', 'customer_type_encoded'
        ]
