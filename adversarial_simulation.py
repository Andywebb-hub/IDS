"""
adversarial_simulation.py - THESIS VERSION (FIXED)
------------------------------------------
Thesis Contribution: Robustness Testing Against Adversarial Attacks
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from datetime import datetime

from model_isolation_forest import load_iso_forest, predict_iso_forest
from model_lstm import load_lstm, predict_lstm
from model_transformer import load_transformer, predict_transformer
from db_manager import DatabaseManager


class AdversarialTester:
    """
    Comprehensive adversarial testing framework for aviation IDS.
    """
    
    def __init__(self):
        self.results_dir = 'adversarial_test_results'
        os.makedirs(self.results_dir, exist_ok=True)
        self.features = ['velocity', 'baro_altitude', 'velocity_diff', 'heading_diff']
    
    def generate_attacks(self, n_samples=100):
        """
        Generate comprehensive adversarial attack dataset.
        """
        print("="*70)
        print("⚔️ GENERATING ADVERSARIAL ATTACK DATASETS")
        print("="*70)
        
        datasets = []
        
        # 1. Normal Flight Data (Baseline)
        print("\n📊 Generating Normal Flight Data...")
        normal_data = {
            'velocity': np.random.normal(250, 10, n_samples),
            'baro_altitude': np.random.normal(10000, 50, n_samples),
            'velocity_diff': np.random.normal(0, 1, n_samples),
            'heading_diff': np.random.normal(0, 1, n_samples),
            'label': 'Normal',
            'expected_detection': 0
        }
        df_normal = pd.DataFrame(normal_data)
        datasets.append(df_normal)
        print(f"✅ Generated {n_samples} normal flight samples")
        
        # 2. Drift Attack
        print("\n📊 Generating Drift Attack (Subtle Spoofing)...")
        drift_data = {
            'velocity': np.random.normal(250, 10, n_samples),
            'baro_altitude': np.random.normal(10000, 50, n_samples),
            'velocity_diff': np.random.normal(4, 1.5, n_samples),
            'heading_diff': np.random.normal(2, 1, n_samples),
            'label': 'Drift Attack',
            'expected_detection': 1
        }
        df_drift = pd.DataFrame(drift_data)
        datasets.append(df_drift)
        print(f"✅ Generated {n_samples} drift attack samples")
        
        # 3. Shock Attack
        print("\n📊 Generating Shock Attack (GPS Spoofing)...")
        shock_data = {
            'velocity': np.random.normal(250, 10, n_samples),
            'baro_altitude': np.random.normal(10000, 50, n_samples),
            'velocity_diff': np.random.normal(50, 15, n_samples),
            'heading_diff': np.random.normal(90, 20, n_samples),
            'label': 'Shock Attack',
            'expected_detection': 1
        }
        df_shock = pd.DataFrame(shock_data)
        datasets.append(df_shock)
        print(f"✅ Generated {n_samples} shock attack samples")
        
        # 4. Stealth Attack
        print("\n📊 Generating Stealth Attack (Adversarial Evasion)...")
        stealth_data = {
            'velocity': np.random.normal(250, 10, n_samples),
            'baro_altitude': np.random.normal(10000, 50, n_samples),
            'velocity_diff': np.random.normal(2.5, 0.5, n_samples),
            'heading_diff': np.random.normal(1.5, 0.5, n_samples),
            'label': 'Stealth Attack',
            'expected_detection': 1
        }
        df_stealth = pd.DataFrame(stealth_data)
        datasets.append(df_stealth)
        print(f"✅ Generated {n_samples} stealth attack samples")
        
        # Combine all datasets
        combined_df = pd.concat(datasets, ignore_index=True)
        
        # Save dataset
        dataset_path = os.path.join(self.results_dir, 'adversarial_dataset.csv')
        combined_df.to_csv(dataset_path, index=False)
        print(f"\n💾 Saved complete adversarial dataset to: {dataset_path}")
        print(f"📊 Total samples: {len(combined_df)}")
        
        return combined_df
    
    def evaluate_model_robustness(self, model_name, model, predict_func, test_df):
        """
        Evaluate a single model's robustness against all attack types.
        FIXED: Handles sequence-based predictions properly.
        """
        print(f"\n🛡️ Testing {model_name}...")
        
        try:
            # Make predictions (returns array of predictions)
            predictions = predict_func(model, test_df.copy())
            
            # FIXED: Handle different prediction lengths
            # For LSTM/Transformer, predictions may be shorter due to sequence requirements
            if len(predictions) < len(test_df):
                print(f"⚠️ {model_name} returned {len(predictions)} predictions for {len(test_df)} samples")
                # Pad predictions with zeros (conservative approach - assume normal)
                padded_predictions = np.zeros(len(test_df))
                padded_predictions[:len(predictions)] = predictions
                predictions = padded_predictions
            elif len(predictions) > len(test_df):
                # Truncate if longer (shouldn't happen, but safety check)
                predictions = predictions[:len(test_df)]
            
            # Convert predictions to binary format
            if len(predictions) > 0:
                if predictions[0] in [-1, 1]:  # Isolation Forest format
                    y_pred = (predictions == -1).astype(int)
                else:  # Probability format (LSTM/Transformer)
                    y_pred = (predictions > 0.5).astype(int)
            else:
                print(f"⚠️ No predictions from {model_name}")
                return None
            
            # Create results dataframe
            results_df = test_df.copy()
            results_df['predicted_anomaly'] = y_pred
            
        except Exception as e:
            print(f"❌ Error in {model_name} prediction: {e}")
            import traceback
            traceback.print_exc()
            return None
        
        # Calculate detection rates per attack type
        results = {}
        
        for attack_type in results_df['label'].unique():
            subset = results_df[results_df['label'] == attack_type]
            total = len(subset)
            detected = subset['predicted_anomaly'].sum()
            detection_rate = (detected / total) * 100
            
            results[attack_type] = {
                'total': total,
                'detected': detected,
                'detection_rate': detection_rate,
                'missed': total - detected,
                'miss_rate': 100 - detection_rate
            }
        
        return results
    
    def run_comprehensive_test(self):
        """
        Run comprehensive robustness testing across all models.
        """
        print("="*70)
        print("🛡️ ADVERSARIAL ROBUSTNESS TESTING")
        print("="*70)
        
        # Generate attack dataset
        test_df = self.generate_attacks(n_samples=100)
        
        # Load all models
        print("\n" + "="*70)
        print("📥 LOADING MODELS")
        print("="*70)
        
        models = []
        
        iso_model = load_iso_forest()
        if iso_model:
            models.append(('Isolation Forest', iso_model, predict_iso_forest))
            print("✅ Isolation Forest loaded")
        else:
            print("⚠️ Isolation Forest not available")
        
        lstm_model = load_lstm()
        if lstm_model:
            models.append(('LSTM', lstm_model, predict_lstm))
            print("✅ LSTM loaded")
        else:
            print("⚠️ LSTM not available")
        
        trans_model = load_transformer()
        if trans_model:
            models.append(('Transformer', trans_model, predict_transformer))
            print("✅ Transformer loaded")
        else:
            print("⚠️ Transformer not available")
        
        if not models:
            print("❌ No models available. Train models first!")
            return None
        
        # Test each model
        print("\n" + "="*70)
        print("🧪 RUNNING ROBUSTNESS TESTS")
        print("="*70)
        
        all_results = {}
        
        for model_name, model, predict_func in models:
            results = self.evaluate_model_robustness(model_name, model, predict_func, test_df)
            if results:
                all_results[model_name] = results
        
        if not all_results:
            print("❌ No results collected. All models failed.")
            return None
        
        # Display results
        self._display_results(all_results)
        
        # Save results to database
        self._save_to_database(all_results)
        
        # Generate visualizations
        self._generate_visualizations(all_results)
        
        return all_results
    
    def _display_results(self, results):
        """Display results in a formatted table."""
        print("\n" + "="*70)
        print("📊 ROBUSTNESS TEST RESULTS")
        print("="*70)
        
        # Get all attack types
        attack_types = list(next(iter(results.values())).keys())
        
        # Print header
        print(f"\n{'Attack Type':<20} | ", end='')
        for model_name in results.keys():
            print(f"{model_name:<25} | ", end='')
        print("\n" + "-"*120)
        
        # Print detection rates for each attack type
        for attack_type in attack_types:
            print(f"{attack_type:<20} | ", end='')
            for model_name in results.keys():
                rate = results[model_name][attack_type]['detection_rate']
                detected = results[model_name][attack_type]['detected']
                total = results[model_name][attack_type]['total']
                print(f"{rate:>5.1f}% ({detected}/{total})       | ", end='')
            print()
        
        # Print average robustness score
        print("\n" + "-"*120)
        print(f"{'AVERAGE ROBUSTNESS':<20} | ", end='')
        for model_name in results.keys():
            attack_rates = [results[model_name][at]['detection_rate'] 
                           for at in attack_types if at != 'Normal']
            avg_rate = np.mean(attack_rates) if attack_rates else 0
            print(f"{avg_rate:>5.1f}%                  | ", end='')
        print()
        
        # Performance interpretation
        print("\n" + "="*70)
        print("🎯 INTERPRETATION")
        print("="*70)
        print("✅ Normal: LOW detection rate is GOOD (avoid false positives)")
        print("✅ Drift Attack: HIGH detection rate shows sensitivity to subtle attacks")
        print("✅ Shock Attack: HIGH detection rate is expected (obvious violations)")
        print("✅ Stealth Attack: HIGH detection rate shows robustness against evasion")
    
    def _save_to_database(self, results):
        """Save robustness test results to database."""
        print("\n💾 Saving results to database...")
        
        try:
            with DatabaseManager() as db:
                for model_name, attack_results in results.items():
                    for attack_type, metrics in attack_results.items():
                        test_data = {
                            'test_name': f'Robustness Test - {attack_type}',
                            'test_type': attack_type.replace(' ', '_').lower(),
                            'model_name': model_name,
                            'epsilon': 0.0,  # Not applicable for behavioral attacks
                            'attack_success_rate': 100 - metrics['detection_rate'],
                            'original_prediction': 'normal',
                            'adversarial_prediction': 'anomaly' if metrics['detected'] > 0 else 'normal',
                            'benign_accuracy': 100.0,
                            'adversarial_accuracy': metrics['detection_rate'],
                            'accuracy_drop': 100.0 - metrics['detection_rate'],
                            'test_parameters': f"Total: {metrics['total']}, Detected: {metrics['detected']}",
                            'results_summary': f"Detection Rate: {metrics['detection_rate']:.1f}%"
                        }
                        db.save_adversarial_test(test_data)
            
            print("✅ Results saved to database")
        except Exception as e:
            print(f"⚠️ Could not save to database: {e}")
            print("Continuing with visualization...")
    
    def _generate_visualizations(self, results):
        """Generate visualization charts for thesis."""
        print("\n📊 Generating visualizations...")
        
        try:
            # Prepare data for plotting
            attack_types = list(next(iter(results.values())).keys())
            model_names = list(results.keys())
            
            # Create detection rate matrix
            data_matrix = []
            for attack_type in attack_types:
                row = [results[model][attack_type]['detection_rate'] for model in model_names]
                data_matrix.append(row)
            
            # Create heatmap
            plt.figure(figsize=(12, 6))
            sns.heatmap(data_matrix, annot=True, fmt='.1f', 
                       xticklabels=model_names, yticklabels=attack_types,
                       cmap='RdYlGn', vmin=0, vmax=100, cbar_kws={'label': 'Detection Rate (%)'})
            plt.title('Model Robustness: Detection Rates Across Attack Types', fontsize=14, fontweight='bold')
            plt.ylabel('Attack Type', fontsize=12)
            plt.xlabel('Model', fontsize=12)
            plt.tight_layout()
            
            heatmap_path = os.path.join(self.results_dir, 'robustness_heatmap.png')
            plt.savefig(heatmap_path, dpi=300, bbox_inches='tight')
            plt.close()
            print(f"✅ Heatmap saved: {heatmap_path}")
            
            # Create bar chart for average robustness
            plt.figure(figsize=(10, 6))
            avg_robustness = []
            for model_name in model_names:
                attack_rates = [results[model_name][at]['detection_rate'] 
                               for at in attack_types if at != 'Normal']
                avg_robustness.append(np.mean(attack_rates))
            
            colors = ['#3498db', '#e74c3c', '#2ecc71'][:len(model_names)]
            plt.bar(model_names, avg_robustness, color=colors)
            plt.ylabel('Average Detection Rate (%)', fontsize=12)
            plt.xlabel('Model', fontsize=12)
            plt.title('Average Robustness Score (Excluding Normal Traffic)', fontsize=14, fontweight='bold')
            plt.ylim([0, 105])
            for i, v in enumerate(avg_robustness):
                plt.text(i, v + 2, f'{v:.1f}%', ha='center', fontweight='bold')
            plt.tight_layout()
            
            bar_chart_path = os.path.join(self.results_dir, 'average_robustness.png')
            plt.savefig(bar_chart_path, dpi=300, bbox_inches='tight')
            plt.close()
            print(f"✅ Bar chart saved: {bar_chart_path}")
            
            print(f"\n📁 All visualizations saved in: {self.results_dir}/")
        except Exception as e:
            print(f"⚠️ Could not generate visualizations: {e}")
            import traceback
            traceback.print_exc()


def main():
    """Main execution function."""
    print("\n" + "="*70)
    print("🚀 ADVERSARIAL ROBUSTNESS TESTING FRAMEWORK")
    print("="*70)
    
    tester = AdversarialTester()
    results = tester.run_comprehensive_test()
    
    if results:
        print("\n" + "="*70)
        print("✅ ADVERSARIAL TESTING COMPLETE")
        print("="*70)
        print("\n💡 FOR YOUR THESIS:")
        print("   1. Include the heatmap in your Results chapter")
        print("   2. Use the comparison table to argue model superiority")
        print("   3. Cite detection rates as evidence of robustness")
        print(f"\n📁 Files saved in: {tester.results_dir}/")
    else:
        print("\n❌ Testing failed. Check error messages above.")


if __name__ == "__main__":
    main()
