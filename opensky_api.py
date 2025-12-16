# opensky_api.py
import requests
import time
import json
from datetime import datetime, timedelta

class OpenSkyAPI:
    def __init__(self, client_id, client_secret):
        self.client_id = client_id
        self.client_secret = client_secret
        self.token = None
        self.token_expiry = None
        self.base_url = "https://opensky-network.org/api"
        
    def get_token(self):
        """Get OAuth2 token from OpenSky"""
        # Check if we have a valid token
        if self.token and self.token_expiry and datetime.now() < self.token_expiry:
            return self.token
            
        try:
            response = requests.post(
                "https://auth.opensky-network.org/auth/realms/opensky-network/protocol/openid-connect/token",
                data={
                    "grant_type": "client_credentials",
                    "client_id": self.client_id,
                    "client_secret": self.client_secret
                },
                headers={"Content-Type": "application/x-www-form-urlencoded"},
                timeout=10
            )
            response.raise_for_status()
            
            token_data = response.json()
            self.token = token_data["access_token"]
            # Set token expiry (30 minutes minus 2 minutes buffer)
            self.token_expiry = datetime.now() + timedelta(seconds=token_data.get("expires_in", 1800) - 120)
            
            print("✅ OpenSky token obtained successfully")
            return self.token
            
        except Exception as e:
            print(f"❌ Error getting OpenSky token: {e}")
            return None
    
    def get_states_all(self, bounding_box=None):
        """Get all aircraft states from OpenSky"""
        token = self.get_token()
        if not token:
            return None
            
        url = f"{self.base_url}/states/all"
        headers = {"Authorization": f"Bearer {token}"}
        params = {}
        
        # Add bounding box to reduce credit usage
        if bounding_box:
            lamin, lomin, lamax, lomax = bounding_box
            params.update({
                "lamin": lamin,
                "lomin": lomin,
                "lamax": lamax,
                "lomax": lomax
            })
        
        try:
            response = requests.get(url, headers=headers, params=params, timeout=15)
            response.raise_for_status()
            
            data = response.json()
            return data.get("states", [])
            
        except requests.exceptions.RequestException as e:
            print(f"❌ Error fetching OpenSky states: {e}")
            # If token expired, clear it and retry once
            if response.status_code == 401:
                print("🔄 Token expired, refreshing...")
                self.token = None
                return self.get_states_all(bounding_box)
            return None

    def calculate_velocity_diff(self, current_velocity, aircraft_id, history_dict, window=5):
        """Calculate velocity difference from recent history"""
        if aircraft_id not in history_dict:
            history_dict[aircraft_id] = []
        
        history = history_dict[aircraft_id]
        history.append((datetime.now(), current_velocity))
        
        # Keep only recent entries
        history[:] = [(ts, vel) for ts, vel in history 
                     if datetime.now() - ts < timedelta(minutes=5)]
        
        if len(history) >= 2:
            # Calculate difference from previous reading
            return current_velocity - history[-2][1]
        return 0.0

    def calculate_heading_diff(self, current_heading, aircraft_id, history_dict, window=5):
        """Calculate heading difference from recent history"""
        if aircraft_id not in history_dict:
            history_dict[aircraft_id] = []
        
        history = history_dict[aircraft_id]
        history.append((datetime.now(), current_heading))
        
        # Keep only recent entries
        history[:] = [(ts, hdg) for ts, hdg in history 
                     if datetime.now() - ts < timedelta(minutes=5)]
        
        if len(history) >= 2:
            # Calculate difference from previous reading
            diff = current_heading - history[-2][1]
            # Normalize heading difference to [-180, 180]
            while diff > 180:
                diff -= 360
            while diff < -180:
                diff += 360
            return diff
        return 0.0

# Initialize the API with your credentials
opensky_api = OpenSkyAPI(
    client_id="anderson_1994-api-client",
    client_secret="smClQSQNnAwubkHqlOOSxO3RUMyuilzm"
)

# Define bounding boxes for different regions to save credits
BOUNDING_BOXES = {
    "us_west": (32.0, -125.0, 42.0, -114.0),  # lamin, lomin, lamax, lomax
    "us_east": (35.0, -85.0, 45.0, -65.0),
    "europe": (45.0, 5.0, 55.0, 15.0),
    "test_small": (37.0, -122.5, 38.0, -121.5)  # Very small area for testing (1 credit)
}