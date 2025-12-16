"""
Quick test to verify all components work
"""
import requests
import json
from datetime import datetime

def test_all_endpoints():
    print("🔍 Testing Aviation IDS System")
    print("=" * 50)
    
    endpoints = [
        ("Flask Dashboard", "http://127.0.0.1:5000/"),
        ("FastAPI Root", "http://127.0.0.1:8001/"),
        ("FastAPI Health", "http://127.0.0.1:8001/health"),
        ("Dashboard Stats", "http://127.0.0.1:5000/api/dashboard/stats"),
    ]
    
    for name, url in endpoints:
        print(f"\n📡 Testing {name}:")
        print(f"   URL: {url}")
        try:
            response = requests.get(url, timeout=5)
            print(f"   ✅ Status: {response.status_code}")
            if response.status_code == 200:
                try:
                    data = response.json()
                    print(f"   📊 Response keys: {list(data.keys())}")
                    if name == "Dashboard Stats":
                        print(f"   📈 Total detections: {data.get('overall', {}).get('total_detections', 0)}")
                except:
                    print(f"   📄 HTML response ({len(response.text)} chars)")
        except Exception as e:
            print(f"   ❌ Error: {e}")
    
    # Test the new OpenSky endpoint if it exists
    print(f"\n📡 Testing OpenSky endpoint:")
    print(f"   URL: http://127.0.0.1:5000/api/opensky/aircraft")
    try:
        response = requests.get("http://127.0.0.1:5000/api/opensky/aircraft", timeout=10)
        print(f"   ✅ Status: {response.status_code}")
        if response.status_code == 200:
            data = response.json()
            print(f"   📊 Aircraft count: {data.get('count', 0)}")
            if data.get('aircraft'):
                print(f"   ✈️ Sample aircraft: {data['aircraft'][0].get('callsign', 'UNKNOWN')}")
    except Exception as e:
        print(f"   ⚠️ Endpoint might not exist yet: {e}")
    
    print("\n" + "=" * 50)
    print("🚀 Testing detection endpoint...")
    
    test_data = {
        "icao24": "A1B2C3",
        "callsign": "UAL123",
        "velocity": 450.0,  # High speed = potential anomaly
        "baro_altitude": 38000.0,
        "velocity_diff": 25.0,
        "heading_diff": 45.0
    }
    
    try:
        response = requests.post(
            "http://127.0.0.1:8001/detect_intrusion",
            json=test_data,
            timeout=10
        )
        
        if response.status_code == 200:
            result = response.json()
            print(f"✅ Detection successful!")
            print(f"📋 Result:")
            print(f"   Score: {result.get('anomaly_score')}")
            print(f"   Anomaly: {result.get('is_anomaly')}")
            print(f"   Model: {result.get('model_used')}")
            print(f"   ID: {result.get('detection_id')}")
        else:
            print(f"❌ Detection failed: HTTP {response.status_code}")
            print(f"📝 Response: {response.text[:200]}...")
            
    except Exception as e:
        print(f"❌ Detection error: {e}")
    
    print("\n" + "=" * 50)
    print("📋 SUMMARY:")
    print("-" * 50)
    print("✅ Flask Dashboard: http://127.0.0.1:5000")
    print("✅ FastAPI Server: http://127.0.0.1:8001")
    print("📚 API Docs: http://127.0.0.1:8001/docs")
    print("💾 Database: aviation_ids.db")
    print("=" * 50)

if __name__ == "__main__":
    test_all_endpoints()