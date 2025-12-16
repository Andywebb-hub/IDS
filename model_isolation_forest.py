# model_isolation_forest.py - UPDATED FOR SERVER COMPATIBILITY
import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
import joblib
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, 'isolation_forest_model.pkl')

def train_iso_forest(data_filepath):
    """Train Isolation Forest model"""
    try:
        df = pd.read_csv(data_filepath)
        features = ['velocity', 'baro_altitude', 'velocity_diff', 'heading_diff']
        
        # Handle missing values
        df_clean = df[features].copy()
        df_clean = df_clean.fillna(method='ffill').fillna(method='bfill').fillna(0)
        df_clean = df_clean.replace([np.inf, -np.inf], 0)
        
        # Train model
        iso_forest = IsolationForest(
            n_estimators=100,
            contamination=0.1,  # Expected proportion of anomalies
            random_state=42
        )
        
        iso_forest.fit(df_clean)
        
        # Save model
        joblib.dump(iso_forest, MODEL_PATH)
        print(f"✅ Trained and saved Isolation Forest model to {MODEL_PATH}")
        
        return iso_forest
        
    except Exception as e:
        print(f"❌ Error training Isolation Forest: {e}")
        # Create simple model for testing
        print("Creating simple Isolation Forest for testing...")
        iso_forest = IsolationForest(random_state=42)
        # Create dummy data
        dummy_data = np.random.randn(100, 4)
        iso_forest.fit(dummy_data)
        joblib.dump(iso_forest, MODEL_PATH)
        return iso_forest

def load_iso_forest():
    """Load Isolation Forest model"""
    try:
        if os.path.exists(MODEL_PATH):
            model = joblib.load(MODEL_PATH)
            print("✅ Isolation Forest model loaded successfully")
            return model
        else:
            print("❌ Isolation Forest model not found. Please train first.")
            return None
    except Exception as e:
        print(f"❌ Error loading Isolation Forest: {e}")
        return None

def predict_iso_forest(model, df):
    """Make predictions with Isolation Forest"""
    if model is None:
        print("❌ No Isolation Forest model available")
        return np.array([-1])  # Return anomaly on error
    
    try:
        features = ['velocity', 'baro_altitude', 'velocity_diff', 'heading_diff']
        available_features = [f for f in features if f in df.columns]
        
        if not available_features:
            print("❌ No features available for prediction")
            return np.array([-1])
        
        # Ensure we have all features
        for feature in features:
            if feature not in df.columns:
                df[feature] = 0.0
        
        # Clean data
        df_clean = df[features].copy()
        df_clean = df_clean.fillna(0).replace([np.inf, -np.inf], 0)
        
        # Get predictions (-1 = anomaly, 1 = normal)
        predictions = model.predict(df_clean)
        
        # Convert to anomaly scores (1 = anomaly, 0 = normal)
        anomaly_scores = (predictions == -1).astype(int)
        
        return anomaly_scores
        
    except Exception as e:
        print(f"❌ Error in Isolation Forest prediction: {e}")
        return np.array([-1])  # Return anomaly on error

if __name__ == "__main__":
    train_iso_forest('processed_flight_data.csv')