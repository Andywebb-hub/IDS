#!/usr/bin/env python3
"""
Deployment script for Enhanced Aviation IDS
"""

import subprocess
import sys
import os
from pathlib import Path

def check_requirements():
    """Check if all requirements are installed"""
    print("🔍 Checking requirements...")
    
    required_packages = [
        'fastapi', 'flask', 'pandas', 'numpy', 'tensorflow',
        'shap', 'sqlalchemy', 'sklearn', 'matplotlib'
    ]
    
    missing = []
    for package in required_packages:
        try:
            __import__(package)
            print(f"✅ {package}")
        except ImportError:
            missing.append(package)
            print(f"❌ {package}")
    
    if missing:
        print(f"\n❌ Missing packages: {', '.join(missing)}")
        print("Install with: pip install " + " ".join(missing))
        return False
    
    return True

def setup_database():
    """Setup database and tables"""
    print("\n🗄️ Setting up database...")
    
    # Create database directory
    Path("data").mkdir(exist_ok=True)
    
    # Initialize database
    import sqlite3
    conn = sqlite3.connect('aviation_ids.db')
    conn.close()
    
    print("✅ Database ready: aviation_ids.db")
    return True

def start_servers():
    """Start all required servers"""
    print("\n🚀 Starting servers...")
    
    # Start FastAPI server in background
    print("Starting Enhanced IDS API (port 8002)...")
    api_process = subprocess.Popen(
        [sys.executable, "main_enhanced.py"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE
    )
    
    # Give API server time to start
    import time
    time.sleep(3)
    
    # Start Flask dashboard
    print("Starting Enhanced Dashboard (port 5001)...")
    dashboard_process = subprocess.Popen(
        [sys.executable, "dashboard_enhanced.py"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE
    )
    
    time.sleep(2)
    
    print("\n" + "="*60)
    print("✅ ENHANCED AVIATION IDS DEPLOYED!")
    print("="*60)
    print("🌐 API Server: http://127.0.0.1:8002")
    print("   - Documentation: http://127.0.0.1:8002/api/docs")
    print("   - Redoc: http://127.0.0.1:8002/api/redoc")
    print("\n📊 Dashboard: http://127.0.0.1:5001")
    print("\n✨ FEATURES:")
    print("   • Database Integration (SQLite)")
    print("   • Explainable AI (SHAP explanations)")
    print("   • Active Learning (Human feedback)")
    print("   • Adversarial Testing")
    print("   • Real-time Monitoring")
    print("="*60)
    print("\nPress Ctrl+C to stop all servers")
    
    try:
        # Keep running
        api_process.wait()
        dashboard_process.wait()
    except KeyboardInterrupt:
        print("\n\n🛑 Stopping servers...")
        api_process.terminate()
        dashboard_process.terminate()
        print("👋 Goodbye!")

def main():
    print("="*60)
    print("🛫 ENHANCED AVIATION IDS DEPLOYMENT")
    print("="*60)
    
    if not check_requirements():
        sys.exit(1)
    
    setup_database()
    start_servers()

if __name__ == "__main__":
    main()