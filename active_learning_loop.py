"""
active_learning_loop.py - THESIS VERSION (FIXED)
----------------------------------------
Thesis Contribution: Human-in-the-Loop Continuous Learning Framework
"""

import pandas as pd
import numpy as np
import os
from datetime import datetime
import json
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import matplotlib.pyplot as plt

from db_manager import DatabaseManager, init_db
from model_isolation_forest import train_iso_forest, load_iso_forest, predict_iso_forest
from model_lstm import train_lstm, load_lstm, predict_lstm
from model_transformer import train_transformer, load_transformer, predict_transformer


class ActiveLearningSystem:
    """
    Manages the complete active learning lifecycle for aviation IDS.
    """
    
    def __init__(self, iteration_number=1):
        self.iteration = iteration_number
        self.results_dir = 'active_learning_results'
        os.makedirs(self.results_dir, exist_ok=True)
        self.performance_log = os.path.join(self.results_dir, 'performance_history.json')
        
    def export_feedback_dataset(self, output_file='augmented_training_data.csv'):
        """
        Extracts verified feedback from database and merges with training data.
        FIXED: More robust database querying.
        """
        print("="*70)
        print("🔄 STEP 1: EXTRACTING HUMAN FEEDBACK FROM DATABASE")
        print("="*70)
        
        try:
            with DatabaseManager() as db:
                # FIXED: Use get_detections method instead of export_to_dataframe
                # Get all detections (last 10,000 to avoid memory issues)
                all_detections_objs = db.get_detections(limit=10000, offset=0)
                
                # Convert to list of dictionaries
                all_detections_data = [det.to_dict() for det in all_detections_objs]
                
                if not all_detections_data:
                    all_detections = pd.DataFrame()
                else:
                    all_detections = pd.DataFrame(all_detections_data)
            
        except Exception as e:
            print(f"⚠️ Error accessing database: {e}")
            print("Trying alternative method...")
            
            # Alternative: Try to read directly from database file if SQLite
            try:
                import sqlite3
                conn = sqlite3.connect('aviation_ids.db')
                all_detections = pd.read_sql_query("SELECT * FROM detections", conn)
                conn.close()
            except Exception as e2:
                print(f"❌ Could not access database: {e2}")
                return False
        
        if all_detections.empty:
            print("⚠️ No data found in database. Run the system first to collect data.")
            return False
        
        print(f"📊 Total detections in database: {len(all_detections)}")
        
        # Filter for rows where human feedback was provided
        # feedback_timestamp is NOT NULL means operator verified this detection
        if 'feedback_timestamp' in all_detections.columns:
            feedback_data = all_detections.dropna(subset=['feedback_timestamp'])
        else:
            print("⚠️ No feedback_timestamp column found. Looking for is_false_positive...")
            if 'is_false_positive' in all_detections.columns:
                # Use rows where is_false_positive is not None
                feedback_data = all_detections[all_detections['is_false_positive'].notna()]
            else:
                print("❌ No feedback mechanism found in database.")
                return False
        
        if feedback_data.empty:
            print("⚠️ No HUMAN FEEDBACK found.")
            print("💡 Go to the Dashboard and verify some detections:")
            print("   - Mark False Positives (system said attack, but it's normal)")
            print("   - Confirm True Positives (system said attack, and it's correct)")
            print("\n💡 ALTERNATIVE: You can simulate feedback for testing:")
            print("   Run: python simulate_feedback.py")
            return False
        
        print(f"✅ Found {len(feedback_data)} operator-verified detections")
        
        # Check for is_false_positive column
        if 'is_false_positive' in feedback_data.columns:
            false_positives = feedback_data['is_false_positive'].sum()
            true_positives = (~feedback_data['is_false_positive']).sum()
            print(f"   - False Positives (to learn from): {false_positives}")
            print(f"   - True Positives (confirmed): {true_positives}")
        
        # Load original training data
        original_file = 'processed_flight_data.csv'
        if os.path.exists(original_file):
            original_df = pd.read_csv(original_file)
            print(f"📂 Loaded original training data: {len(original_df)} rows")
        else:
            print("⚠️ No original training data found. Using only feedback data.")
            original_df = pd.DataFrame()
        
        # Define features
        features = ['velocity', 'baro_altitude', 'velocity_diff', 'heading_diff']
        
        # Check if features exist in feedback data
        missing_features = [f for f in features if f not in feedback_data.columns]
        if missing_features:
            print(f"⚠️ Missing features in feedback data: {missing_features}")
            print("Cannot proceed without required features.")
            return False
        
        # Prepare feedback data for merging
        feedback_subset = feedback_data[features].copy()
        
        # Merge datasets
        if not original_df.empty and all(f in original_df.columns for f in features):
            augmented_df = pd.concat([original_df[features], feedback_subset], ignore_index=True)
        else:
            augmented_df = feedback_subset
        
        # Remove duplicates and clean
        augmented_df = augmented_df.drop_duplicates()
        augmented_df = augmented_df.dropna()
        
        if augmented_df.empty:
            print("❌ No valid data after cleaning.")
            return False
        
        # Save augmented dataset
        augmented_df.to_csv(output_file, index=False)
        
        print(f"✅ Augmented dataset created: {len(augmented_df)} rows")
        print(f"   - Original: {len(original_df) if not original_df.empty else 0}")
        print(f"   - Feedback: {len(feedback_subset)}")
        print(f"   - Final (after dedup): {len(augmented_df)}")
        print(f"📁 Saved to: {output_file}")
        
        return True
    
    def evaluate_model(self, model_name, model, predict_func, test_data_file='test_flight_data.csv'):
        """
        Evaluate a single model's performance.
        """
        if not os.path.exists(test_data_file):
            print(f"⚠️ Test file {test_data_file} not found. Creating synthetic test data...")
            test_df = self._create_synthetic_test_data(n_samples=100)
        else:
            test_df = pd.read_csv(test_data_file)
        
        features = ['velocity', 'baro_altitude', 'velocity_diff', 'heading_diff']
        
        # Ensure all features exist
        for feature in features:
            if feature not in test_df.columns:
                test_df[feature] = 0.0
        
        try:
            # Measure inference time
            import time
            start_time = time.time()
            predictions = predict_func(model, test_df.copy())
            inference_time = (time.time() - start_time) / len(test_df) * 1000  # ms per sample
            
            # Handle different prediction lengths (LSTM/Transformer may return fewer)
            if len(predictions) < len(test_df):
                padded_predictions = np.zeros(len(test_df))
                padded_predictions[:len(predictions)] = predictions
                predictions = padded_predictions
            elif len(predictions) > len(test_df):
                predictions = predictions[:len(test_df)]
            
            # For demonstration, create synthetic labels
            if 'label' in test_df.columns:
                y_true = test_df['label'].values
            else:
                y_true = ((test_df['velocity_diff'].abs() > 3) | 
                         (test_df['heading_diff'].abs() > 3)).astype(int).values
            
            # Convert predictions to binary
            if len(predictions) > 0:
                if predictions[0] in [-1, 1]:  # Isolation Forest format
                    y_pred = (predictions == -1).astype(int)
                else:  # Probability format
                    y_pred = (predictions > 0.5).astype(int)
            else:
                y_pred = np.zeros(len(y_true))
            
            # Ensure same length
            min_len = min(len(y_true), len(y_pred))
            y_true = y_true[:min_len]
            y_pred = y_pred[:min_len]
            
            # Calculate metrics
            metrics = {
                'model_name': model_name,
                'accuracy': float(accuracy_score(y_true, y_pred)),
                'precision': float(precision_score(y_true, y_pred, zero_division=0)),
                'recall': float(recall_score(y_true, y_pred, zero_division=0)),
                'f1_score': float(f1_score(y_true, y_pred, zero_division=0)),
                'inference_time_ms': round(inference_time, 2),
                'iteration': self.iteration,
                'timestamp': datetime.now().isoformat()
            }
            
            return metrics
            
        except Exception as e:
            print(f"⚠️ Error evaluating {model_name}: {e}")
            import traceback
            traceback.print_exc()
            return {
                'model_name': model_name,
                'accuracy': 0.0,
                'precision': 0.0,
                'recall': 0.0,
                'f1_score': 0.0,
                'inference_time_ms': 0.0,
                'iteration': self.iteration,
                'timestamp': datetime.now().isoformat()
            }
    
    def _create_synthetic_test_data(self, n_samples=100):
        """Create synthetic test data for evaluation."""
        data = {
            'velocity': np.random.normal(250, 10, n_samples),
            'baro_altitude': np.random.normal(10000, 50, n_samples),
            'velocity_diff': np.random.normal(0, 2, n_samples),
            'heading_diff': np.random.normal(0, 2, n_samples),
        }
        # Add some anomalies
        anomaly_indices = np.random.choice(n_samples, n_samples // 10, replace=False)
        for idx in anomaly_indices:
            data['velocity_diff'][idx] += np.random.uniform(5, 10)
            data['heading_diff'][idx] += np.random.uniform(5, 10)
        
        return pd.DataFrame(data)
    
    def retrain_and_evaluate(self):
        """
        Complete active learning cycle: retrain all models and evaluate performance.
        """
        print("\n" + "="*70)
        print(f"🧠 ACTIVE LEARNING ITERATION #{self.iteration}")
        print("="*70)
        
        # Step 1: Export feedback dataset
        augmented_data_file = f'augmented_training_data_iter_{self.iteration}.csv'
        if not self.export_feedback_dataset(augmented_data_file):
            print("❌ Cannot proceed without feedback data.")
            print("\n💡 To continue, you need to:")
            print("   1. Run the main system: python main.py")
            print("   2. Open dashboard: python dashboard.py")
            print("   3. Mark some detections as correct/false positive")
            print("   4. Run this script again")
            return None
        
        # Step 2: Measure BEFORE-retraining performance
        print("\n" + "="*70)
        print("📊 STEP 2: MEASURING BASELINE PERFORMANCE (BEFORE RETRAINING)")
        print("="*70)
        
        baseline_metrics = []
        
        # Load existing models
        iso_model = load_iso_forest()
        lstm_model = load_lstm()
        trans_model = load_transformer()
        
        if iso_model:
            metrics = self.evaluate_model('Isolation Forest (Before)', iso_model, predict_iso_forest)
            baseline_metrics.append(metrics)
            print(f"Isolation Forest - F1: {metrics['f1_score']:.4f}, Time: {metrics['inference_time_ms']:.2f}ms")
        
        if lstm_model:
            metrics = self.evaluate_model('LSTM (Before)', lstm_model, predict_lstm)
            baseline_metrics.append(metrics)
            print(f"LSTM - F1: {metrics['f1_score']:.4f}, Time: {metrics['inference_time_ms']:.2f}ms")
        
        if trans_model:
            metrics = self.evaluate_model('Transformer (Before)', trans_model, predict_transformer)
            baseline_metrics.append(metrics)
            print(f"Transformer - F1: {metrics['f1_score']:.4f}, Time: {metrics['inference_time_ms']:.2f}ms")
        
        if not baseline_metrics:
            print("⚠️ No models available for evaluation. Train models first:")
            print("   python model_isolation_forest.py")
            print("   python model_lstm.py")
            print("   python model_transformer.py")
        
        # Step 3: Retrain all models
        print("\n" + "="*70)
        print("🔧 STEP 3: RETRAINING MODELS WITH AUGMENTED DATA")
        print("="*70)
        
        print("\n🔸 Retraining Isolation Forest...")
        try:
            train_iso_forest(augmented_data_file)
        except Exception as e:
            print(f"⚠️ Isolation Forest training failed: {e}")
        
        print("\n🔸 Retraining LSTM...")
        try:
            train_lstm(augmented_data_file)
        except Exception as e:
            print(f"⚠️ LSTM training failed: {e}")
        
        print("\n🔸 Retraining Transformer...")
        try:
            train_transformer(augmented_data_file)
        except Exception as e:
            print(f"⚠️ Transformer training failed: {e}")
        
        # Step 4: Measure AFTER-retraining performance
        print("\n" + "="*70)
        print("📊 STEP 4: MEASURING IMPROVED PERFORMANCE (AFTER RETRAINING)")
        print("="*70)
        
        improved_metrics = []
        
        # Reload retrained models
        iso_model = load_iso_forest()
        lstm_model = load_lstm()
        trans_model = load_transformer()
        
        if iso_model:
            metrics = self.evaluate_model('Isolation Forest (After)', iso_model, predict_iso_forest)
            improved_metrics.append(metrics)
            print(f"Isolation Forest - F1: {metrics['f1_score']:.4f}, Time: {metrics['inference_time_ms']:.2f}ms")
        
        if lstm_model:
            metrics = self.evaluate_model('LSTM (After)', lstm_model, predict_lstm)
            improved_metrics.append(metrics)
            print(f"LSTM - F1: {metrics['f1_score']:.4f}, Time: {metrics['inference_time_ms']:.2f}ms")
        
        if trans_model:
            metrics = self.evaluate_model('Transformer (After)', trans_model, predict_transformer)
            improved_metrics.append(metrics)
            print(f"Transformer - F1: {metrics['f1_score']:.4f}, Time: {metrics['inference_time_ms']:.2f}ms")
        
        # Step 5: Calculate and display improvements
        if baseline_metrics and improved_metrics and len(baseline_metrics) == len(improved_metrics):
            print("\n" + "="*70)
            print("📈 STEP 5: PERFORMANCE IMPROVEMENT ANALYSIS")
            print("="*70)
            
            for before, after in zip(baseline_metrics, improved_metrics):
                model_name = before['model_name'].replace(' (Before)', '')
                f1_improvement = (after['f1_score'] - before['f1_score']) * 100
                
                print(f"\n{model_name}:")
                print(f"  F1-Score: {before['f1_score']:.4f} → {after['f1_score']:.4f} ({f1_improvement:+.2f}%)")
                print(f"  Accuracy: {before['accuracy']:.4f} → {after['accuracy']:.4f}")
                print(f"  Precision: {before['precision']:.4f} → {after['precision']:.4f}")
                print(f"  Recall: {before['recall']:.4f} → {after['recall']:.4f}")
        
        # Step 6: Save results
        print("\n" + "="*70)
        print("💾 STEP 6: SAVING RESULTS")
        print("="*70)
        
        try:
            with DatabaseManager() as db:
                for metrics in improved_metrics:
                    db.save_model_performance({
                        'model_name': metrics['model_name'],
                        'model_version': f'iteration_{self.iteration}',
                        'accuracy': metrics['accuracy'],
                        'precision': metrics['precision'],
                        'recall': metrics['recall'],
                        'f1_score': metrics['f1_score'],
                        'training_duration_seconds': 0,
                        'evaluation_notes': f"Active Learning Iteration {self.iteration}"
                    })
            print("✅ Results saved to database")
        except Exception as e:
            print(f"⚠️ Could not save to database: {e}")
        
        # Save to JSON for plotting
        history = self._load_performance_history()
        history[f'iteration_{self.iteration}'] = {
            'baseline': baseline_metrics,
            'improved': improved_metrics
        }
        self._save_performance_history(history)
        print("✅ Results saved to JSON")
        
        # Step 7: Generate visualization
        self._generate_improvement_plot(history)
        
        print("\n" + "="*70)
        print("✅ ACTIVE LEARNING CYCLE COMPLETE")
        print("="*70)
        print(f"📁 Results saved in: {self.results_dir}/")
        
        return improved_metrics
    
    def _load_performance_history(self):
        """Load performance history from JSON file."""
        if os.path.exists(self.performance_log):
            try:
                with open(self.performance_log, 'r') as f:
                    return json.load(f)
            except:
                return {}
        return {}
    
    def _save_performance_history(self, history):
        """Save performance history to JSON file."""
        try:
            with open(self.performance_log, 'w') as f:
                json.dump(history, f, indent=2)
        except Exception as e:
            print(f"⚠️ Could not save performance history: {e}")
    
    def _generate_improvement_plot(self, history):
        """Generate F1-score improvement plot over iterations."""
        try:
            iterations = sorted([k for k in history.keys() if k.startswith('iteration_')])
            
            if len(iterations) < 1:
                print("ℹ️ Need at least 1 iteration to generate plot")
                return
            
            model_names = ['Isolation Forest', 'LSTM', 'Transformer']
            data = {name: {'iterations': [], 'f1_scores': []} for name in model_names}
            
            for iteration_key in iterations:
                iteration_num = int(iteration_key.split('_')[1])
                
                # Use 'improved' metrics if available, otherwise 'baseline'
                metrics_list = history[iteration_key].get('improved', history[iteration_key].get('baseline', []))
                
                for metrics in metrics_list:
                    for model_name in model_names:
                        if model_name in metrics['model_name']:
                            data[model_name]['iterations'].append(iteration_num)
                            data[model_name]['f1_scores'].append(metrics['f1_score'])
            
            # Create plot
            plt.figure(figsize=(10, 6))
            
            for model_name, values in data.items():
                if values['iterations']:
                    plt.plot(values['iterations'], values['f1_scores'], 
                            marker='o', label=model_name, linewidth=2)
            
            plt.xlabel('Iteration Number', fontsize=12)
            plt.ylabel('F1-Score', fontsize=12)
            plt.title('Active Learning: Model Performance Improvement Over Iterations', fontsize=14, fontweight='bold')
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            
            plot_path = os.path.join(self.results_dir, 'f1_improvement_over_iterations.png')
            plt.savefig(plot_path, dpi=300)
            plt.close()
            print(f"📊 Performance improvement plot saved: {plot_path}")
        except Exception as e:
            print(f"⚠️ Could not generate plot: {e}")
            import traceback
            traceback.print_exc()


def main():
    """Main execution function."""
    init_db()  # Ensure database is initialized
    
    # Determine iteration number
    iteration = 1
    
    # Check if previous iterations exist
    if os.path.exists('active_learning_results/performance_history.json'):
        try:
            with open('active_learning_results/performance_history.json', 'r') as f:
                history = json.load(f)
                iteration = len([k for k in history.keys() if k.startswith('iteration_')]) + 1
        except:
            iteration = 1
    
    print(f"\n{'='*70}")
    print(f"🚀 STARTING ACTIVE LEARNING ITERATION #{iteration}")
    print(f"{'='*70}\n")
    
    # Create active learning system and run
    al_system = ActiveLearningSystem(iteration_number=iteration)
    results = al_system.retrain_and_evaluate()
    
    if results:
        print("\n✅ Active learning cycle completed successfully!")
        print("💡 To run another iteration:")
        print("   1. Collect more data through the main system")
        print("   2. Have operators verify more detections in the dashboard")
        print("   3. Run this script again")
    else:
        print("\n⚠️ Active learning cycle incomplete.")
        print("Please follow the instructions above to add operator feedback.")


if __name__ == "__main__":
    main()
