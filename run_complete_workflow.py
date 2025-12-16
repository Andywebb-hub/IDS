"""
Complete workflow for Aviation IDS project
"""
import subprocess
import time
import sys
import os

def run_command(command, description):
    """Run a command and print status"""
    print(f"\n{'='*60}")
    print(f"📋 {description}")
    print(f"{'='*60}")
    print(f"💻 Command: {command}")
    
    try:
        result = subprocess.run(command, shell=True, capture_output=True, text=True)
        
        if result.returncode == 0:
            print(f"✅ Success!")
            if result.stdout.strip():
                print(f"Output:\n{result.stdout[:500]}...")  # First 500 chars
        else:
            print(f"❌ Failed with return code {result.returncode}")
            if result.stderr:
                print(f"Error:\n{result.stderr}")
            return False
        
        return True
        
    except Exception as e:
        print(f"❌ Exception: {e}")
        return False

def main():
    """Run the complete workflow"""
    print("\n" + "="*70)
    print("🚀 AVIATION IDS - COMPLETE WORKFLOW")
    print("="*70)
    
    steps = [
        {
            "description": "1. Check system requirements",
            "command": "python --version && pip list | grep -E '(tensorflow|scikit-learn|flask|fastapi|sqlalchemy)'"
        },
        {
            "description": "2. Initialize database",
            "command": "python database.py"
        },
        {
            "description": "3. Collect real flight data (30 minutes)",
            "command": "python collect_real_data.py"
        },
        {
            "description": "4. Preprocess collected data",
            "command": "python data_preprocessing.py"
        },
        {
            "description": "5. Train models on real data",
            "command": "python train_from_real_data.py"
        },
        {
            "description": "6. Evaluate model performance",
            "command": "python evaluate_models.py"
        },
        {
            "description": "7. Start FastAPI detection server (in background)",
            "command": "start cmd /k python main.py"
        },
        {
            "description": "8. Start Flask dashboard",
            "command": "start cmd /k python dashboard.py"
        },
        {
            "description": "9. Generate performance report",
            "command": "python generate_report.py"
        }
    ]
    
    # Ask user which steps to run
    print("\nSelect steps to run (comma-separated, or 'all'):")
    for i, step in enumerate(steps):
        print(f"  [{i+1}] {step['description']}")
    
    selection = input("\nYour choice: ").strip()
    
    if selection.lower() == 'all':
        steps_to_run = list(range(len(steps)))
    else:
        try:
            steps_to_run = [int(s.strip())-1 for s in selection.split(',')]
        except:
            print("❌ Invalid selection")
            return
    
    # Run selected steps
    for step_idx in steps_to_run:
        if 0 <= step_idx < len(steps):
            step = steps[step_idx]
            success = run_command(step['command'], step['description'])
            
            if not success and step_idx < 6:  # Stop if early step fails
                print("⚠️ Workflow stopped due to failure")
                break
            
            # Small delay between steps
            time.sleep(2)
    
    print("\n" + "="*70)
    print("🎯 WORKFLOW COMPLETE")
    print("="*70)
    print("\n📊 Next steps:")
    print("1. Open browser to http://127.0.0.1:5000 for dashboard")
    print("2. Test API at http://127.0.0.1:8001/api/docs")
    print("3. Check model_evaluation_results.csv for performance metrics")
    print("4. Review generated plots in current directory")

if __name__ == "__main__":
    main()