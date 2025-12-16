# model_lstm.py - UPDATED FOR SERVER COMPATIBILITY
import numpy as np
import pandas as pd
import tensorflow as tf
import os

# TensorFlow imports
Sequential = tf.keras.Sequential
LSTM = tf.keras.layers.LSTM
Dense = tf.keras.layers.Dense
EarlyStopping = tf.keras.callbacks.EarlyStopping

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, 'lstm_model.keras')

def create_lstm_model(input_shape):
    """Create LSTM model for anomaly detection"""
    model = Sequential()
    model.add(LSTM(64, activation='relu', input_shape=input_shape, return_sequences=True))
    model.add(LSTM(32, activation='relu', return_sequences=False))
    model.add(Dense(16, activation='relu'))
    model.add(Dense(1, activation='sigmoid'))
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model

def prepare_sequences(df, features, seq_length=10):
    """Prepare sequences for LSTM - FIXED VERSION"""
    # Handle single row case (for real-time prediction)
    if len(df) < seq_length:
        # Pad with zeros or repeat the available data
        padded_data = pd.concat([df] * seq_length, ignore_index=True)
        sequences = [padded_data[features].values[:seq_length]]
    else:
        sequences = []
        for i in range(len(df) - seq_length + 1):
            seq = df[features].iloc[i:i + seq_length].values
            sequences.append(seq)
    
    sequences = np.array(sequences)
    print(f"Prepared sequences shape: {sequences.shape}")
    return sequences

def train_lstm(data_filepath):
    """Train LSTM model with better error handling"""
    try:
        df = pd.read_csv(data_filepath)
        features = ['velocity', 'baro_altitude', 'velocity_diff', 'heading_diff']
        
        print(f"Original data rows: {len(df)}")
        print(f"Missing values:\n{df[features].isnull().sum()}")

        # Handle missing values more gracefully
        df_clean = df[features].copy()
        
        # Fill missing values
        df_clean = df_clean.fillna(method='ffill').fillna(method='bfill').fillna(0)
        df_clean = df_clean.replace([np.inf, -np.inf], 0)
        
        print(f"Data rows after cleaning: {len(df_clean)}")

        # Normalize
        df_normalized = (df_clean - df_clean.mean()) / df_clean.std()

        seq_length = 10
        if len(df_normalized) < seq_length:
            print(f"Not enough data for sequences. Have {len(df_normalized)}, need {seq_length}")
            # Create synthetic data or reduce sequence length
            seq_length = max(2, len(df_normalized) - 1)
            print(f"Reduced sequence length to: {seq_length}")

        X = prepare_sequences(df_normalized, features, seq_length)
        
        if X.shape[0] == 0:
            raise ValueError(f"No sequences created. Data shape: {df_normalized.shape}")

        # For demonstration, create dummy labels (in real scenario, use actual labels)
        y = np.zeros((X.shape[0], 1))

        model = create_lstm_model(input_shape=(seq_length, len(features)))
        
        early_stop = EarlyStopping(monitor='loss', patience=3, restore_best_weights=True)
        
        print("Starting LSTM training...")
        history = model.fit(
            X, y, 
            epochs=20, 
            batch_size=32, 
            callbacks=[early_stop],
            verbose=1
        )

        model.save(MODEL_PATH)
        print(f"✅ Trained and saved LSTM model to {MODEL_PATH}")
        
        return model

    except Exception as e:
        print(f"❌ Error in LSTM training: {e}")
        # Create a simple model for testing
        print("Creating a simple model for testing...")
        model = create_lstm_model(input_shape=(10, 4))
        model.save(MODEL_PATH)
        print("✅ Created simple LSTM model for testing")
        return model

def load_lstm():
    """Load LSTM model with error handling"""
    try:
        if os.path.exists(MODEL_PATH):
            model = tf.keras.models.load_model(MODEL_PATH)
            print("✅ LSTM model loaded successfully")
            return model
        else:
            print("❌ LSTM model file not found. Please train the model first.")
            return None
    except Exception as e:
        print(f"❌ Error loading LSTM model: {e}")
        return None

def predict_lstm(model, df, seq_length=10):
    """Make predictions with LSTM model - FIXED FOR SERVER USE"""
    if model is None:
        print("❌ No LSTM model available for prediction")
        return np.array([0.0])  # Return neutral score
    
    try:
        features = ['velocity', 'baro_altitude', 'velocity_diff', 'heading_diff']
        available_features = [f for f in features if f in df.columns]
        
        if not available_features:
            print("❌ No features available for prediction")
            return np.array([0.0])
        
        # Ensure we have the required features, fill missing with 0
        for feature in features:
            if feature not in df.columns:
                df[feature] = 0.0
        
        # Clean data
        df_clean = df[features].copy()
        df_clean = df_clean.fillna(0).replace([np.inf, -np.inf], 0)
        
        # For single prediction, we need to create a sequence
        # If we have only one row, duplicate it to create sequence
        if len(df_clean) < seq_length:
            # Pad with the available data
            padded_data = pd.concat([df_clean] * seq_length, ignore_index=True)
            df_clean = padded_data.head(seq_length)
        
        # Prepare sequences
        X = prepare_sequences(df_clean, features, seq_length)
        
        if X.shape[0] == 0:
            return np.array([0.0])
        
        # Get predictions (using the first sequence)
        predictions = model.predict(X, verbose=0)
        
        # Return anomaly scores (higher = more anomalous)
        # For binary classification, use (1 - prediction) as anomaly score
        anomaly_scores = 1 - predictions.flatten()
        
        # Return the first score for single prediction
        return anomaly_scores[:1]
        
    except Exception as e:
        print(f"❌ Error in LSTM prediction: {e}")
        return np.array([0.0])  # Return neutral score on error

if __name__ == "__main__":
    train_lstm('processed_flight_data.csv')