"""
Script to collect and label real data from OpenSky for evaluation
"""
import pandas as pd
from datetime import datetime, timedelta
import time
from opensky_api import opensky_api, BOUNDING_BOXES
import numpy as np

def collect_extended_dataset(hours=24, interval_seconds=30):
    """
    Collect extended dataset from OpenSky for proper evaluation
    
    Args:
        hours: Number of hours to collect data
        interval_seconds: Seconds between API calls
    """
    
    all_states = []
    velocity_history = {}
    heading_history = {}
    
    print(f"Starting data collection for {hours} hours...")
    print(f"Interval: {interval_seconds} seconds")
    print(f"Expected calls: {(hours * 3600) / interval_seconds:.0f}")
    
    start_time = datetime.now()
    end_time = start_time + timedelta(hours=hours)
    
    call_count = 0
    aircraft_count = 0
    
    while datetime.now() < end_time:
        try:
            # Use test bounding box to save credits
            states = opensky_api.get_states_all(
                bounding_box=BOUNDING_BOXES["test_small"]
            )
            
            if states:
                call_count += 1
                timestamp = datetime.now()
                
                for aircraft in states:
                    # Extract data
                    icao24 = aircraft[0]
                    velocity = aircraft[9] if aircraft[9] is not None else 0.0
                    baro_altitude = aircraft[7] if aircraft[7] is not None else 0.0
                    true_track = aircraft[10] if aircraft[10] is not None else 0.0
                    on_ground = aircraft[8] if len(aircraft) > 8 else True
                    
                    # Skip if on ground or missing critical data
                    if on_ground or velocity is None:
                        continue
                    
                    # Calculate differences
                    velocity_diff = opensky_api.calculate_velocity_diff(
                        velocity, icao24, velocity_history
                    )
                    heading_diff = opensky_api.calculate_heading_diff(
                        true_track, icao24, heading_history
                    )
                    
                    # Store data
                    flight_data = {
                        'timestamp': timestamp.isoformat(),
                        'icao24': icao24,
                        'callsign': aircraft[1] if aircraft[1] is not None else 'UNKNOWN',
                        'velocity': velocity,
                        'baro_altitude': baro_altitude,
                        'velocity_diff': velocity_diff,
                        'heading_diff': heading_diff,
                        'vertical_rate': aircraft[11] if aircraft[11] is not None else 0.0,
                        'latitude': aircraft[6] if aircraft[6] is not None else 0.0,
                        'longitude': aircraft[5] if aircraft[5] is not None else 0.0,
                        'on_ground': on_ground
                    }
                    
                    all_states.append(flight_data)
                    aircraft_count += 1
                
                print(f"Call {call_count}: Collected {len(states)} aircraft states "
                      f"(Total: {aircraft_count})")
            
            # Wait for next interval
            time.sleep(interval_seconds)
            
        except Exception as e:
            print(f"Error during collection: {e}")
            time.sleep(interval_seconds)
    
    # Convert to DataFrame
    df = pd.DataFrame(all_states)
    
    # Save to CSV
    filename = f"real_time_dataset_{start_time.strftime('%Y%m%d_%H%M')}.csv"
    df.to_csv(filename, index=False)
    
    # Generate statistics
    print("\n" + "="*50)
    print("DATA COLLECTION SUMMARY")
    print("="*50)
    print(f"Collection period: {hours} hours")
    print(f"Total API calls: {call_count}")
    print(f"Total aircraft states collected: {len(df)}")
    print(f"Unique aircraft: {df['icao24'].nunique()}")
    print(f"File saved: {filename}")
    
    # Basic statistics
    if len(df) > 0:
        print("\nStatistics:")
        print(f"Velocity range: {df['velocity'].min():.1f} to {df['velocity'].max():.1f} m/s")
        print(f"Altitude range: {df['baro_altitude'].min():.0f} to {df['baro_altitude'].max():.0f} m")
        print(f"Mean velocity: {df['velocity'].mean():.1f} m/s")
        print(f"Mean altitude: {df['baro_altitude'].mean():.0f} m")
    
    return df

def detect_potential_anomalies(df):
    """
    Apply basic anomaly detection rules to label the data
    This creates ground truth for evaluation
    """
    
    print("\nDetecting potential anomalies in collected data...")
    
    # Initialize anomaly labels
    df['is_anomaly'] = 0
    
    # Rule 1: Extreme velocity changes (> 50 m/s difference)
    velocity_threshold = 50
    df.loc[abs(df['velocity_diff']) > velocity_threshold, 'is_anomaly'] = 1
    
    # Rule 2: Extreme altitude (< 100m or > 13000m for commercial)
    df.loc[(df['baro_altitude'] < 100) & (df['baro_altitude'] > 0), 'is_anomaly'] = 1
    df.loc[df['baro_altitude'] > 13000, 'is_anomaly'] = 1
    
    # Rule 3: Rapid heading changes (> 45 degrees)
    heading_threshold = 45
    df.loc[abs(df['heading_diff']) > heading_threshold, 'is_anomaly'] = 1
    
    # Rule 4: Negative altitude (error condition)
    df.loc[df['baro_altitude'] < 0, 'is_anomaly'] = 1
    
    anomaly_count = df['is_anomaly'].sum()
    anomaly_percentage = (anomaly_count / len(df)) * 100
    
    print(f"Detected {anomaly_count} potential anomalies ({anomaly_percentage:.2f}%)")
    print("\nAnomaly breakdown:")
    print(f"  Extreme velocity changes: {len(df[abs(df['velocity_diff']) > velocity_threshold])}")
    print(f"  Extreme altitude: {len(df[(df['baro_altitude'] < 100) | (df['baro_altitude'] > 13000)])}")
    print(f"  Rapid heading changes: {len(df[abs(df['heading_diff']) > heading_threshold])}")
    print(f"  Negative altitude: {len(df[df['baro_altitude'] < 0])}")
    
    # Save labeled dataset
    labeled_filename = "labeled_anomaly_dataset.csv"
    df.to_csv(labeled_filename, index=False)
    print(f"\n✅ Labeled dataset saved to: {labeled_filename}")
    
    return df

if __name__ == "__main__":
    # Collect 2 hours of data for evaluation (adjust as needed)
    print("Starting real data collection for evaluation...")
    df = collect_extended_dataset(hours=2, interval_seconds=60)
    
    # Detect and label anomalies
    labeled_df = detect_potential_anomalies(df)
    
    print("\n" + "="*50)
    print("EVALUATION DATASET READY")
    print("="*50)
    print("You can now run evaluate_models.py with this real dataset.")