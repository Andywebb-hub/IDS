"""
Get real aircraft data from OpenSky
"""
from opensky_api import opensky_api, BOUNDING_BOXES
import pandas as pd
from datetime import datetime
import json

def get_live_aircraft():
    """Get live aircraft data from OpenSky"""
    print("🛫 Getting live aircraft data...")
    
    try:
        # Use test bounding box
        states = opensky_api.get_states_all(
            bounding_box=BOUNDING_BOXES["test_small"]
        )
        
        if not states:
            print("❌ No aircraft data received")
            return []
        
        print(f"✅ Received {len(states)} aircraft")
        
        aircraft_list = []
        for aircraft in states:
            # Extract data (OpenSky API format)
            # [0]: icao24, [1]: callsign, [6]: latitude, [5]: longitude,
            # [7]: baro_altitude, [9]: velocity, [10]: true_track
            
            icao24 = aircraft[0] if aircraft[0] else "UNKNOWN"
            callsign = aircraft[1] if aircraft[1] else "UNKNOWN"
            
            # Only include aircraft with valid data
            if icao24 != "UNKNOWN":
                aircraft_data = {
                    "icao24": icao24,
                    "callsign": callsign.strip() if callsign else "UNKNOWN",
                    "latitude": aircraft[6] if aircraft[6] else 0.0,
                    "longitude": aircraft[5] if aircraft[5] else 0.0,
                    "baro_altitude": aircraft[7] if aircraft[7] else 0.0,
                    "velocity": aircraft[9] if aircraft[9] else 0.0,
                    "true_track": aircraft[10] if aircraft[10] else 0.0,
                    "timestamp": datetime.now().isoformat()
                }
                aircraft_list.append(aircraft_data)
        
        # Save to file
        if aircraft_list:
            df = pd.DataFrame(aircraft_list)
            df.to_csv('live_aircraft.csv', index=False)
            print(f"💾 Saved {len(aircraft_list)} aircraft to live_aircraft.csv")
            
            # Show sample
            print("\n📋 Sample aircraft:")
            for i, ac in enumerate(aircraft_list[:5]):
                print(f"  {i+1}. {ac['callsign']} ({ac['icao24']}) - "
                      f"Vel: {ac['velocity']:.1f}m/s, Alt: {ac['baro_altitude']:.0f}m")
        
        return aircraft_list
        
    except Exception as e:
        print(f"❌ Error getting aircraft data: {e}")
        return []

def send_test_detections(aircraft_list):
    """Send aircraft data to detection API"""
    print("\n🚀 Sending test detections to API...")
    
    import requests
    
    if not aircraft_list:
        print("❌ No aircraft data to send")
        return
    
    for i, aircraft in enumerate(aircraft_list[:3]):  # Send first 3
        try:
            # Prepare detection data
            detection_data = {
                "icao24": aircraft["icao24"],
                "callsign": aircraft["callsign"],
                "velocity": aircraft["velocity"],
                "baro_altitude": aircraft["baro_altitude"],
                "velocity_diff": 0.0,  # Would need history to calculate
                "heading_diff": 0.0     # Would need history to calculate
            }
            
            print(f"\n📡 Sending detection for {aircraft['callsign']}...")
            response = requests.post(
                "http://127.0.0.1:8001/detect_intrusion",
                json=detection_data,
                timeout=10
            )
            
            if response.status_code == 200:
                result = response.json()
                print(f"  ✅ Detection successful!")
                print(f"  📊 Score: {result.get('anomaly_score', 0):.3f}")
                print(f"  🚨 Anomaly: {result.get('is_anomaly', False)}")
                print(f"  🤖 Model: {result.get('model_used', 'unknown')}")
            else:
                print(f"  ❌ Failed: HTTP {response.status_code}")
                print(f"  📝 Response: {response.text[:100]}...")
                
        except requests.exceptions.ConnectionError:
            print(f"  ❌ Cannot connect to API server")
            print(f"  💡 Check if main.py is running on port 8001")
            break
        except Exception as e:
            print(f"  ❌ Error: {e}")

if __name__ == "__main__":
    print("=" * 60)
    print("🛫 REAL AIRCRAFT DATA COLLECTOR")
    print("=" * 60)
    
    # Get live aircraft
    aircraft = get_live_aircraft()
    
    if aircraft:
        # Try to send to API
        send_test_detections(aircraft)
    
    print("\n" + "=" * 60)
    print("📋 NEXT STEPS:")
    print("=" * 60)
    print("1. Ensure main.py is running")
    print("2. Check API at http://127.0.0.1:8001")
    print("3. Run this script to populate database")
    print("=" * 60)