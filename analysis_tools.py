# analysis_tools.py
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from datetime import datetime

def analyze_detection_log():
    """Analyze the detection log for patterns"""
    try:
        df = pd.read_csv('live_detections_log.csv')
        
        print("\n📊 DETECTION ANALYSIS REPORT")
        print("=" * 50)
        
        # Basic stats
        total_detections = len(df)
        anomalies = df['is_anomaly'].sum()
        anomaly_rate = (anomalies / total_detections) * 100
        
        print(f"Total detections: {total_detections}")
        print(f"Anomalies detected: {anomalies}")
        print(f"Anomaly rate: {anomaly_rate:.2f}%")
        
        # Score distribution
        print(f"\n📈 Anomaly Score Distribution:")
        print(f"Mean: {df['anomaly_score'].mean():.3f}")
        print(f"Std: {df['anomaly_score'].std():.3f}")
        print(f"Min: {df['anomaly_score'].min():.3f}")
        print(f"Max: {df['anomaly_score'].max():.3f}")
        
        # Model performance
        if 'model_used' in df.columns:
            print(f"\n🤖 Model Usage:")
            model_counts = df['model_used'].value_counts()
            for model, count in model_counts.items():
                print(f"  {model}: {count} detections ({count/total_detections*100:.1f}%)")
        
        # Flight parameter ranges
        print(f"\n✈️ Flight Parameter Ranges:")
        print(f"Velocity: {df['velocity'].min():.1f} to {df['velocity'].max():.1f} m/s")
        print(f"Altitude: {df['baro_altitude'].min():.0f} to {df['baro_altitude'].max():.0f} m")
        
        return df
        
    except FileNotFoundError:
        print("❌ No detection log found. Run the system first to collect data.")
        return None

def plot_anomaly_distribution():
    """Create visualization of anomaly scores"""
    try:
        df = pd.read_csv('live_detections_log.csv')
        
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        
        # Histogram of anomaly scores
        axes[0,0].hist(df['anomaly_score'], bins=20, alpha=0.7, color='skyblue', edgecolor='black')
        axes[0,0].set_xlabel('Anomaly Score')
        axes[0,0].set_ylabel('Frequency')
        axes[0,0].set_title('Distribution of Anomaly Scores')
        axes[0,0].grid(True, alpha=0.3)
        
        # Velocity vs Altitude with anomaly coloring
        scatter = axes[0,1].scatter(df['velocity'], df['baro_altitude'], 
                                   c=df['anomaly_score'], cmap='viridis', alpha=0.6)
        axes[0,1].set_xlabel('Velocity (m/s)')
        axes[0,1].set_ylabel('Altitude (m)')
        axes[0,1].set_title('Flight Parameters Colored by Anomaly Score')
        plt.colorbar(scatter, ax=axes[0,1])
        axes[0,1].grid(True, alpha=0.3)
        
        # Model comparison (if multiple models)
        if 'model_used' in df.columns:
            model_scores = df.groupby('model_used')['anomaly_score'].mean()
            axes[1,0].bar(model_scores.index, model_scores.values, color='lightgreen', alpha=0.7)
            axes[1,0].set_xlabel('Model')
            axes[1,0].set_ylabel('Average Anomaly Score')
            axes[1,0].set_title('Average Anomaly Score by Model')
            axes[1,0].tick_params(axis='x', rotation=45)
        
        # Anomaly rate over time
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        df['hour'] = df['timestamp'].dt.hour
        hourly_anomalies = df.groupby('hour')['is_anomaly'].mean()
        axes[1,1].plot(hourly_anomalies.index, hourly_anomalies.values * 100, marker='o')
        axes[1,1].set_xlabel('Hour of Day')
        axes[1,1].set_ylabel('Anomaly Rate (%)')
        axes[1,1].set_title('Anomaly Rate by Hour of Day')
        axes[1,1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('detection_analysis.png', dpi=150, bbox_inches='tight')
        print("✅ Analysis plot saved as 'detection_analysis.png'")
        
    except Exception as e:
        print(f"❌ Error in analysis: {e}")