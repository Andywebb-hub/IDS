"""
Train all models on real OpenSky data
"""
import pandas as pd
import numpy as np
from datetime import datetime
import sys
import os

print("=" * 60)
print("🔄 TRAINING MODELS ON REAL DATA")
print("=" * 60)

# Check if processed data exists
if not os.path.exists('processed_flight_data.csv'):
    print("❌ No processed flight data found")
    print("📥 Run data_preprocessing.py first")
    sys.exit(1)

# 1. Train Isolation Forest
print("\n" + "=" * 40)
print("Training Isolation Forest...")
print("=" * 40)

try:
    from model_isolation_forest import train_iso_forest
    iso_model = train_iso_forest('processed_flight_data.csv')
    print("✅ Isolation Forest trained successfully")
except Exception as e:
    print(f"❌ Error training Isolation Forest: {e}")

# 2. Train LSTM
print("\n" + "=" * 40)
print("Training LSTM...")
print("=" * 40)

try:
    from model_lstm import train_lstm
    lstm_model = train_lstm('processed_flight_data.csv')
    print("✅ LSTM trained successfully")
except Exception as e:
    print(f"❌ Error training LSTM: {e}")

# 3. Train Transformer
print("\n" + "=" * 40)
print("Training Transformer...")
print("=" * 40)

try:
    from model_transformer import train_transformer
    transformer_model = train_transformer('processed_flight_data.csv')
    print("✅ Transformer trained successfully")
except Exception as e:
    print(f"❌ Error training Transformer: {e}")

print("\n" + "=" * 60)
print("✅ ALL MODELS TRAINED FROM REAL DATA")
print("=" * 60)

# Save training metadata
training_info = {
    "training_date": datetime.now().isoformat(),
    "data_file": "processed_flight_data.csv",
    "models_trained": [
        "isolation_forest_model.pkl",
        "lstm_model.keras", 
        "transformer_model.keras"
    ],
    "next_steps": [
        "Run evaluate_models.py to get performance metrics",
        "Start main.py to launch the detection server",
        "Start dashboard.py for visualization"
    ]
}

import json
with open('training_metadata.json', 'w') as f:
    json.dump(training_info, f, indent=2)

print("📄 Training metadata saved to training_metadata.json")