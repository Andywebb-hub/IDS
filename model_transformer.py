import numpy as np
import pandas as pd
import tensorflow as tf
import os

Input = tf.keras.layers.Input
Dense = tf.keras.layers.Dense
LayerNormalization = tf.keras.layers.LayerNormalization
MultiHeadAttention = tf.keras.layers.MultiHeadAttention
Dropout = tf.keras.layers.Dropout
Flatten = tf.keras.layers.Flatten
Model = tf.keras.Model
EarlyStopping = tf.keras.callbacks.EarlyStopping

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, 'transformer_model.keras')


def transformer_encoder(inputs, head_size, num_heads, ff_dim, dropout=0):
    x = MultiHeadAttention(key_dim=head_size, num_heads=num_heads, dropout=dropout)(inputs, inputs)
    x = Dropout(dropout)(x)
    x = LayerNormalization(epsilon=1e-6)(x)
    res = x + inputs

    x = Dense(ff_dim, activation='relu')(res)
    x = Dropout(dropout)(x)
    x = Dense(inputs.shape[-1])(x)
    x = LayerNormalization(epsilon=1e-6)(x)
    return x + res


def create_transformer_model(input_shape):
    inputs = Input(shape=input_shape)
    x = transformer_encoder(inputs, head_size=64, num_heads=4, ff_dim=128, dropout=0.1)
    x = Flatten()(x)
    outputs = Dense(1, activation='sigmoid')(x)
    model = Model(inputs, outputs)
    model.compile(optimizer='adam', loss='mse')
    return model


def prepare_sequences(df, features, seq_length=10):
    sequences = []
    for i in range(len(df) - seq_length + 1):
        seq = df[features].iloc[i:i + seq_length].values
        sequences.append(seq)
    sequences = np.array(sequences)
    print(f"Prepared sequences shape: {sequences.shape}")
    return sequences


def train_transformer(data_filepath):
    df = pd.read_csv(data_filepath)
    features = ['velocity', 'baro_altitude', 'velocity_diff', 'heading_diff']

    print(f"Original data rows: {len(df)}")
    print(df[features].describe())
    print("Checking missing values:")
    print(df[features].isnull().sum())

    # Drop rows with missing features (diffs may have NaNs if preprocessing incomplete)
    df = df[features].dropna()
    if len(df) < 10:
        raise ValueError(f"Not enough data after dropping NaNs to form sequences: only {len(df)} rows")

    df = df.replace([np.inf, -np.inf], 0)
    df = (df - df.mean()) / df.std()

    seq_length = 10
    if len(df) < seq_length:
        print(f"Warning: Data rows ({len(df)}) less than sequence length ({seq_length}). Adjusting seq_length.")
        seq_length = len(df)

    X = prepare_sequences(df, features, seq_length)
    if len(X.shape) != 3 or X.shape[0] == 0:
        raise ValueError(f"Prepared sequences have invalid shape {X.shape}")

    y = np.zeros((X.shape[0], 1))  # dummy labels for un/semisupervised training

    model = create_transformer_model(input_shape=(seq_length, len(features)))
    early_stop = EarlyStopping(monitor='loss', patience=3, restore_best_weights=True)
    model.fit(X, y, epochs=20, batch_size=32, callbacks=[early_stop])

    model.save(MODEL_PATH)
    print(f"Trained and saved Transformer model at {MODEL_PATH}")


def load_transformer():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Transformer model file '{MODEL_PATH}' not found. Train the model first.")
    return tf.keras.models.load_model(MODEL_PATH)


def predict_transformer(model, df, seq_length=10):
    features = ['velocity', 'baro_altitude', 'velocity_diff', 'heading_diff']

    df = df[features].dropna()
    df = df.replace([np.inf, -np.inf], 0)
    df = (df - df.mean()) / df.std()

    if len(df) < seq_length:
        seq_length = len(df)

    X = prepare_sequences(df, features, seq_length)
    preds = model.predict(X)
    anomaly_scores = 1 - preds.flatten()
    return anomaly_scores


if __name__ == "__main__":
    train_transformer('processed_flight_data.csv')
