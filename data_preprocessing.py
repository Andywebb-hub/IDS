import pandas as pd
import numpy as np


def preprocess_flight_data(input_file, output_file):
    """Preprocess flight data for AI models"""

    df = pd.read_csv(input_file)
    print(f"Original data shape: {df.shape}")

    print("Available columns:", df.columns.tolist())

    # Convert timestamps to datetime (important for correct sorting)
    for time_col in ['time_position', 'last_contact']:
        if time_col in df.columns:
            df[time_col] = pd.to_datetime(df[time_col], unit='s', errors='coerce')

    # Sort data by aircraft and time
    if 'icao24' in df.columns and 'time_position' in df.columns:
        df.sort_values(by=['icao24', 'time_position'], inplace=True)

    # Fill numerical missing values with forward/backward fill then mean
    numerical_columns = df.select_dtypes(include=[np.number]).columns
    for col in numerical_columns:
        if df[col].isnull().any():
            df[col] = df[col].ffill().bfill().fillna(df[col].mean())

    print("\nMissing values after initial fill:")
    print(df.isnull().sum())

    # Correct column names: velocity_diff & heading_diff with grouping and sorting
    if 'velocity' in df.columns:
        df['velocity_diff'] = df.groupby('icao24')['velocity'].diff().fillna(0)

    # Use 'true_track' instead of 'heading' for heading measurements
    if 'true_track' in df.columns:
        df['heading_diff'] = df.groupby('icao24')['true_track'].diff()
        # Handle wrap-around 0-360 degrees
        df['heading_diff'] = df['heading_diff'].apply(
            lambda x: ((x + 180) % 360) - 180 if pd.notnull(x) else 0)
        df['heading_diff'] = df['heading_diff'].abs().fillna(0)

    # Select features for modeling
    feature_columns = ['velocity', 'baro_altitude', 'latitude', 'longitude', 'velocity_diff', 'heading_diff']
    feature_columns = [col for col in feature_columns if col in df.columns]

    processed_df = df[feature_columns].copy()

    # Fill any remaining NaNs safely
    processed_df.fillna(0, inplace=True)

    print(f"\nFinal processed data shape: {processed_df.shape}")
    print("Final columns:", processed_df.columns.tolist())

    processed_df.to_csv(output_file, index=False)
    print(f"Processed data saved to: {output_file}")

    return processed_df


if __name__ == "__main__":
    try:
        preprocess_flight_data('raw_flight_data.csv', 'processed_flight_data.csv')
    except FileNotFoundError:
        print("Raw flight data file not found. Please ensure 'raw_flight_data.csv' exists.")
