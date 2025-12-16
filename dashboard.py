from flask import Flask, render_template, jsonify, request
from sqlalchemy.orm import Session
from sqlalchemy import func, cast, Integer
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import io
import base64
from datetime import datetime, timedelta
import json
import os
import random
import threading
import time
import requests
from concurrent.futures import ThreadPoolExecutor

# Import SQLAlchemy components
from database import SessionLocal, DetectionEvent
from db_manager import DatabaseManager

# Try to import OpenSky API
try:
    from opensky_api import opensky_api
    OPENSKY_AVAILABLE = True
except ImportError:
    OPENSKY_AVAILABLE = False
    print("⚠️ OpenSky API module not available")

app = Flask(__name__, template_folder='templates')

# Global variables for real-time detection
detection_executor = ThreadPoolExecutor(max_workers=5)
is_detection_running = False
last_detection_time = None

# Helper function for realistic callsigns
def generate_realistic_callsign(icao24=None):
    """Generate realistic airline callsign"""
    airline_codes = {
        'A': 'UAL', 'B': 'BAW', 'C': 'CAL', 'D': 'DAL', 
        'E': 'EZY', 'F': 'FDX', 'G': 'GFA', 'H': 'HVN',
        'I': 'IBE', 'J': 'JAL', 'K': 'KAL', 'L': 'LOT',
        'M': 'MAH', 'N': 'NKS', 'O': 'OAL', 'P': 'PAL',
        'Q': 'QFA', 'R': 'RYR', 'S': 'SWA', 'T': 'THY',
        'U': 'UAE', 'V': 'VIR', 'W': 'WJA', 'X': 'XAX',
        'Y': 'EYW', 'Z': 'AZU'
    }
    
    if icao24 and len(icao24) > 0:
        first_char = icao24[0].upper()
        airline = airline_codes.get(first_char, 'FLT')
    else:
        airline = random.choice(['UAL', 'DAL', 'AAL', 'SWA', 'BAW', 'AFR', 'KLM'])
    
    flight_num = random.randint(100, 9999)
    return f"{airline}{flight_num}"

# ========== REAL-TIME DETECTION FUNCTIONS ==========
def send_to_detection_api(aircraft_data):
    """Send aircraft data to FastAPI detection endpoint"""
    try:
        # Convert OpenSky data to detection format
        detection_data = {
            "icao24": aircraft_data.get("icao24", ""),
            "callsign": aircraft_data.get("callsign", ""),
            "velocity": aircraft_data.get("velocity", 0.0),
            "baro_altitude": aircraft_data.get("baro_altitude", 0.0),
            "velocity_diff": random.uniform(-10, 10),  # For demo, in real system use actual diff
            "heading_diff": random.uniform(-20, 20)     # For demo, in real system use actual diff
        }
        
        # Send to FastAPI
        response = requests.post(
            "http://127.0.0.1:8001/detect_intrusion",
            json=detection_data,
            timeout=5
        )
        
        if response.status_code == 200:
            result = response.json()
            print(f"✅ Detection for {aircraft_data['callsign']}: Score={result['anomaly_score']:.3f}")
            return True
        else:
            print(f"❌ Detection failed for {aircraft_data['callsign']}: {response.status_code}")
            return False
            
    except Exception as e:
        print(f"❌ Error sending detection for {aircraft_data.get('callsign', 'unknown')}: {e}")
        return False

def get_real_aircraft_data():
    """Get real aircraft data from OpenSky API"""
    try:
        if not OPENSKY_AVAILABLE:
            return []
        
        # Try different bounding boxes to find aircraft
        bounding_boxes = [
            (37.0, -122.5, 38.0, -121.5),    # San Francisco Bay Area
            (40.5, -74.5, 41.0, -73.5),      # New York Area
            (51.0, 0.0, 52.0, 1.0),          # London Area
            (33.5, -118.5, 34.5, -117.5),    # Los Angeles Area
            (41.5, -88.5, 42.5, -87.5)       # Chicago Area
        ]
        
        for bbox in bounding_boxes:
            try:
                states = opensky_api.get_states_all(bounding_box=bbox)
                if states and len(states) > 0:
                    aircraft_list = []
                    for aircraft in states[:15]:  # Limit to 15 aircraft
                        icao24 = aircraft[0] if aircraft[0] else f"X{random.randint(100000, 999999)}"
                        callsign = aircraft[1] if aircraft[1] else generate_realistic_callsign(icao24)
                        
                        # Skip if missing critical data
                        if not aircraft[7] or not aircraft[9]:  # Missing altitude or velocity
                            continue
                        
                        aircraft_data = {
                            "icao24": icao24,
                            "callsign": callsign.strip(),
                            "baro_altitude": aircraft[7] or 0.0,
                            "velocity": aircraft[9] or 0.0,
                            "latitude": aircraft[6] or 0.0,
                            "longitude": aircraft[5] or 0.0,
                            "true_track": aircraft[10] or 0.0,
                            "vertical_rate": aircraft[11] or 0.0
                        }
                        
                        # Only include if we have reasonable data
                        if aircraft_data["baro_altitude"] > 0 and aircraft_data["velocity"] > 0:
                            aircraft_list.append(aircraft_data)
                    
                    if aircraft_list:
                        return aircraft_list
            except Exception as e:
                print(f"OpenSky API error for bbox {bbox}: {e}")
                continue
        
        return []
        
    except Exception as e:
        print(f"Error in get_real_aircraft_data: {e}")
        return []

def process_real_time_detections():
    """Background thread to process real-time detections"""
    global is_detection_running, last_detection_time
    
    print("🚀 Starting real-time aircraft detection...")
    
    while is_detection_running:
        try:
            # Get real aircraft data
            aircraft_list = get_real_aircraft_data()
            
            if aircraft_list:
                print(f"📡 Found {len(aircraft_list)} real aircraft")
                
                # Send each aircraft for detection
                for aircraft in aircraft_list:
                    detection_executor.submit(send_to_detection_api, aircraft)
                
                last_detection_time = datetime.now()
            
            # Wait before next scan (adjust frequency as needed)
            time.sleep(10)  # Check every 10 seconds
            
        except Exception as e:
            print(f"❌ Error in real-time detection: {e}")
            time.sleep(30)  # Wait longer on error

# ========== NEW DEBUG ENDPOINTS ==========
@app.route('/api/debug/database')
def debug_database():
    """Debug endpoint to see database contents"""
    db = SessionLocal()
    try:
        # Get total count
        total_count = db.query(func.count(DetectionEvent.id)).scalar() or 0
        
        # Get all detections
        detections = db.query(DetectionEvent).order_by(
            DetectionEvent.timestamp.desc()
        ).limit(50).all()
        
        # Get model usage
        model_counts = db.query(
            DetectionEvent.model_used,
            func.count(DetectionEvent.id)
        ).group_by(DetectionEvent.model_used).all()
        
        # Get latest detection time
        latest = db.query(DetectionEvent.timestamp).order_by(
            DetectionEvent.timestamp.desc()
        ).first()
        
        return jsonify({
            "total_detections": total_count,
            "model_counts": {model: count for model, count in model_counts},
            "latest_detection_time": latest[0].isoformat() if latest and latest[0] else None,
            "recent_detections": [
                {
                    "id": d.id,
                    "icao24": d.icao24,
                    "callsign": d.callsign,
                    "score": d.anomaly_score,
                    "is_anomaly": d.is_anomaly,
                    "model_used": d.model_used,
                    "timestamp": d.timestamp.isoformat() if d.timestamp else None,
                    "velocity": d.velocity,
                    "baro_altitude": d.baro_altitude
                }
                for d in detections
            ]
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500
    finally:
        db.close()

@app.route('/api/detection/control', methods=['POST', 'GET'])
def control_detection():
    """Start/stop real-time detection or check status"""
    global is_detection_running
    
    if request.method == 'GET':
        # Return current status
        return jsonify({
            "success": True,
            "status": "running" if is_detection_running else "stopped",
            "last_detection_time": last_detection_time.isoformat() if last_detection_time else None,
            "opensky_available": OPENSKY_AVAILABLE
        })
    
    # POST method handling
    data = request.json or {}
    action = data.get('action', '').strip().lower()
    
    if action == 'start' and not is_detection_running:
        is_detection_running = True
        threading.Thread(target=process_real_time_detections, daemon=True).start()
        return jsonify({
            "success": True,
            "message": "Real-time detection started",
            "status": "running"
        })
    
    elif action == 'stop' and is_detection_running:
        is_detection_running = False
        return jsonify({
            "success": True,
            "message": "Real-time detection stopping...",
            "status": "stopping"
        })
    
    elif action == 'status':
        return jsonify({
            "success": True,
            "status": "running" if is_detection_running else "stopped",
            "last_detection_time": last_detection_time.isoformat() if last_detection_time else None,
            "opensky_available": OPENSKY_AVAILABLE
        })
    
    else:
        return jsonify({
            "success": False,
            "error": f"Invalid action: {action}"
        }), 400

# ========== FIXED DASHBOARD ROUTES ==========
@app.route('/')
def index():
    """Dashboard homepage"""
    return render_template('dashboard_enhanced.html')

@app.route('/api/dashboard/stats')
def dashboard_stats():
    """Get comprehensive dashboard statistics"""
    db = SessionLocal()
    try:
        with DatabaseManager(db) as db_manager:
            # Get statistics for last 24 hours
            stats = db_manager.get_detection_stats(hours=24)
        
        # Get model stats
        model_stats = db.query(
            DetectionEvent.model_used,
            func.count(DetectionEvent.id).label('count'),
            func.avg(DetectionEvent.anomaly_score).label('avg_score'),
            func.sum(cast(DetectionEvent.is_anomaly, Integer)).label('anomalies')
        ).group_by(DetectionEvent.model_used).order_by(
            func.count(DetectionEvent.id).desc()
        ).all()
        
        # Recent activity (last 24 hours)
        last_24h = datetime.utcnow() - timedelta(hours=24)
        
        hourly_activity = db.query(
            func.strftime('%H', DetectionEvent.timestamp).label('hour'),
            func.count(DetectionEvent.id).label('count'),
            func.sum(cast(DetectionEvent.is_anomaly, Integer)).label('anomalies')
        ).filter(DetectionEvent.timestamp >= last_24h).group_by(
            func.strftime('%H', DetectionEvent.timestamp)
        ).order_by('hour').all()
        
        # Get first and last detection timestamps
        first_detection = db.query(DetectionEvent.timestamp).order_by(
            DetectionEvent.timestamp.asc()
        ).first()
        last_detection = db.query(DetectionEvent.timestamp).order_by(
            DetectionEvent.timestamp.desc()
        ).first()
        
        # Get false positives count
        false_positives = db.query(func.count(DetectionEvent.id)).filter(
            DetectionEvent.is_false_positive == True
        ).scalar() or 0
        
        # Calculate correct predictions
        total_anomalies = stats.get('anomalies', 0)
        correct_predictions = max(0, total_anomalies - false_positives)
        
        return jsonify({
            "overall": {
                "total_detections": stats.get('total_detections', 0),
                "total_anomalies": total_anomalies,
                "avg_score": stats.get('average_score', 0),
                "anomaly_rate": stats.get('anomaly_rate', 0),
                "false_positive_rate": stats.get('false_positive_rate', 0),
                "first_detection": first_detection[0].isoformat() if first_detection and first_detection[0] else None,
                "last_detection": last_detection[0].isoformat() if last_detection and last_detection[0] else None,
                "real_time_status": "running" if is_detection_running else "stopped"
            },
            "models": [{
                "model_used": m.model_used or "unknown",
                "count": m.count or 0,
                "avg_score": float(m.avg_score) if m.avg_score else 0,
                "anomalies": m.anomalies or 0
            } for m in model_stats],
            "hourly_activity": [{
                "hour": f"{h.hour}:00" if hasattr(h, 'hour') else f"{h.hour}:00",
                "count": h.count or 0,
                "anomalies": h.anomalies or 0
            } for h in hourly_activity],
            "feedback": {
                "total_feedback": false_positives,
                "correct_predictions": correct_predictions,
                "incorrect_predictions": false_positives
            },
            "timestamp": datetime.now().isoformat()
        })
    except Exception as e:
        print(f"Error in dashboard_stats: {e}")
        # Return empty stats
        return jsonify({
            "overall": {
                "total_detections": 0,
                "total_anomalies": 0,
                "avg_score": 0,
                "anomaly_rate": 0,
                "false_positive_rate": 0,
                "first_detection": None,
                "last_detection": None,
                "real_time_status": "stopped"
            },
            "models": [],
            "hourly_activity": [],
            "feedback": {
                "total_feedback": 0,
                "correct_predictions": 0,
                "incorrect_predictions": 0
            },
            "timestamp": datetime.now().isoformat()
        })
    finally:
        db.close()

@app.route('/api/detections/recent')
def get_recent_detections_api():
    """Get recent detections with pagination"""
    limit = request.args.get('limit', 20, type=int)
    offset = request.args.get('offset', 0, type=int)
    
    db = SessionLocal()
    try:
        with DatabaseManager(db) as db_manager:
            detections = db_manager.get_detections(limit=limit, offset=offset)
        
        # Convert to list of dictionaries
        detections_list = []
        for detection in detections:
            det_dict = detection.to_dict()
            
            # Add feedback info
            det_dict['feedback_provided'] = detection.is_false_positive is not None
            det_dict['feedback_correct'] = not detection.is_false_positive if detection.is_anomaly else None
            det_dict['feedback_notes'] = detection.operator_notes
            
            detections_list.append(det_dict)
        
        return jsonify({
            "detections": detections_list,
            "count": len(detections_list),
            "limit": limit,
            "offset": offset
        })
    except Exception as e:
        print(f"Error in get_recent_detections_api: {e}")
        return jsonify({
            "error": str(e),
            "detections": [],
            "count": 0
        }), 500
    finally:
        db.close()

@app.route('/api/feedback/submit', methods=['POST'])
def submit_feedback_api():
    """Submit feedback through dashboard"""
    data = request.json
    
    if not data or 'detection_id' not in data:
        return jsonify({
            "success": False,
            "error": "Missing detection_id"
        }), 400
    
    db = SessionLocal()
    try:
        # Get the detection
        detection = db.query(DetectionEvent).filter(
            DetectionEvent.id == data['detection_id']
        ).first()
        
        if not detection:
            return jsonify({
                "success": False,
                "error": "Detection not found"
            }), 404
        
        # Update feedback
        notes = data.get('notes', '')
        
        if 'is_correct' in data and not data['is_correct']:
            detection.is_false_positive = True
            detection.operator_notes = f"False positive: {notes}"
        else:
            detection.is_false_positive = False
            if notes:
                detection.operator_notes = f"Confirmed: {notes}"
        
        detection.feedback_timestamp = datetime.utcnow()
        db.commit()
        
        return jsonify({
            "success": True,
            "message": "Feedback submitted successfully",
            "detection_id": detection.id
        })
            
    except Exception as e:
        db.rollback()
        print(f"Error in submit_feedback_api: {e}")
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500
    finally:
        db.close()

# ========== OPENSKY ENDPOINT ==========
@app.route('/api/opensky/aircraft')
def get_opensky_aircraft():
    """Get real aircraft data and optionally send for detection"""
    auto_detect = request.args.get('auto_detect', 'false').lower() == 'true'
    
    try:
        if OPENSKY_AVAILABLE:
            # Try to get real data
            try:
                aircraft_list = get_real_aircraft_data()
                
                if aircraft_list:
                    # If auto-detection is requested, send each aircraft for detection
                    if auto_detect:
                        for aircraft in aircraft_list:
                            detection_executor.submit(send_to_detection_api, aircraft)
                    
                    return jsonify({
                        "count": len(aircraft_list),
                        "aircraft": aircraft_list,
                        "source": "OpenSky",
                        "auto_detections_sent": auto_detect,
                        "timestamp": datetime.now().isoformat()
                    })
            except Exception as e:
                print(f"OpenSky API error: {e}")
        
        # Return empty if no real data
        return jsonify({
            "count": 0,
            "aircraft": [],
            "source": "none",
            "message": "No real aircraft data available",
            "timestamp": datetime.now().isoformat()
        })
        
    except Exception as e:
        print(f"Error in get_opensky_aircraft: {e}")
        return jsonify({
            "error": str(e),
            "aircraft": [],
            "count": 0
        }), 500

@app.route('/api/detection/test_real')
def test_real_detection():
    """Test endpoint to fetch real aircraft and send for detection"""
    try:
        # Get real aircraft data
        aircraft_list = get_real_aircraft_data()
        
        if not aircraft_list:
            return jsonify({
                "success": False,
                "message": "No real aircraft data available"
            })
        
        # Send each for detection
        results = []
        for aircraft in aircraft_list:
            success = send_to_detection_api(aircraft)
            results.append({
                "callsign": aircraft["callsign"],
                "success": success
            })
        
        return jsonify({
            "success": True,
            "message": f"Sent {len(aircraft_list)} real aircraft for detection",
            "results": results
        })
        
    except Exception as e:
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500

# ========== TEST ENDPOINTS ==========
@app.route('/api/test/connection')
def test_connection():
    """Test connection to FastAPI"""
    try:
        response = requests.get("http://127.0.0.1:8001/health", timeout=5)
        if response.status_code == 200:
            return jsonify({
                "success": True,
                "fastapi_status": "online",
                "response": response.json()
            })
        else:
            return jsonify({
                "success": False,
                "fastapi_status": "error",
                "status_code": response.status_code
            })
    except Exception as e:
        return jsonify({
            "success": False,
            "fastapi_status": "offline",
            "error": str(e)
        })

@app.route('/api/test/detection')
def test_detection():
    """Test endpoint to trigger a detection"""
    try:
        # Create test flight data
        test_data = {
            "icao24": "TEST001",
            "callsign": "TEST",
            "velocity": 250.5,
            "baro_altitude": 35000.0,
            "velocity_diff": 5.2,
            "heading_diff": 12.3
        }
        
        response = requests.post("http://127.0.0.1:8001/detect_intrusion", 
                               json=test_data, timeout=5)
        
        if response.status_code == 200:
            return jsonify({
                "success": True,
                "message": "Test detection successful",
                "result": response.json()
            })
        else:
            return jsonify({
                "success": False,
                "error": f"API returned {response.status_code}",
                "response": response.text
            }), 500
            
    except Exception as e:
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500

# ========== POPULATE DEMO DATA ENDPOINT ==========
@app.route('/api/populate/demo')
def populate_demo_data():
    """Populate database with demo aircraft data"""
    db = SessionLocal()
    try:
        with DatabaseManager(db) as db_manager:
            # Create realistic demo aircraft
            airlines = ['UAL', 'DAL', 'AAL', 'SWA', 'FDX', 'UPS', 'EIN', 'BAW', 'AFR', 'KLM']
            models = ['isolation_forest', 'lstm', 'transformer', 'ensemble']
            created_count = 0
            
            for i in range(20):  # Create 20 demo records
                airline = random.choice(airlines)
                flight_num = random.randint(100, 9999)
                callsign = f"{airline}{flight_num}"
                icao24 = f"A{random.randint(100000, 999999):06d}"
                
                # Realistic flight parameters
                velocity = random.uniform(200, 300)  # 200-300 m/s
                altitude = random.uniform(30000, 40000)  # 30,000-40,000 ft
                
                # Some anomalies (20% of data)
                is_anomaly = random.random() < 0.2
                if is_anomaly:
                    velocity = random.uniform(350, 450)  # Too fast
                    altitude = random.uniform(1000, 5000)  # Too low
                
                anomaly_score = min(1.0, (velocity - 200) / 300)  # Higher speed = higher score
                if is_anomaly:
                    anomaly_score = random.uniform(0.6, 0.95)  # High scores for anomalies
                
                detection_record = {
                    "icao24": icao24,
                    "callsign": callsign,
                    "velocity": velocity,
                    "baro_altitude": altitude,
                    "velocity_diff": random.uniform(-10, 10),
                    "heading_diff": random.uniform(-20, 20),
                    "anomaly_score": anomaly_score,
                    "model_used": random.choice(models),
                    "is_anomaly": is_anomaly,
                    "processing_time_ms": random.uniform(20, 100),
                    "confidence": anomaly_score,
                    "version": "demo"
                }
                
                db_detection = db_manager.create_detection(detection_record)
                created_count += 1
            
            return jsonify({
                "success": True,
                "message": f"Created {created_count} demo aircraft detections",
                "created": created_count,
                "timestamp": datetime.now().isoformat()
            })
            
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500
    finally:
        db.close()

# ========== VISUALIZATION ENDPOINTS ==========
@app.route('/api/visualizations/anomaly_trend')
def anomaly_trend_chart():
    """Generate anomaly trend visualization"""
    try:
        # Create sample chart
        dates = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
        totals = [100, 120, 110, 130, 115, 105, 125]
        anomalies = [3, 5, 2, 6, 4, 3, 5]
        
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(dates, anomalies, 'r-', label='Anomalies', linewidth=2, marker='o')
        ax.plot(dates, totals, 'b-', alpha=0.3, label='Total', linewidth=1)
        ax.set_title('Weekly Anomaly Trend')
        ax.set_ylabel('Count')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # Convert to base64
        buf = io.BytesIO()
        fig.savefig(buf, format='png', dpi=100, bbox_inches='tight')
        plt.close(fig)
        buf.seek(0)
        image_base64 = base64.b64encode(buf.getvalue()).decode('utf-8')
        buf.close()
        
        return jsonify({
            "plot": f"data:image/png;base64,{image_base64}",
            "dates": dates,
            "totals": totals,
            "anomalies": anomalies
        })
    except Exception as e:
        print(f"Error in anomaly_trend_chart: {e}")
        return jsonify({"error": str(e)}), 500

@app.route('/api/visualizations/feature_importance')
def feature_importance_chart():
    """Generate feature importance visualization"""
    try:
        features = ['Velocity', 'Altitude', 'Velocity Diff', 'Heading Diff']
        importance = [0.35, 0.25, 0.25, 0.15]
        
        fig, ax = plt.subplots(figsize=(10, 6))
        bars = ax.barh(features, importance, color=['#ff9999', '#66b3ff', '#99ff99', '#ffcc99'])
        ax.set_xlabel('Importance Score')
        ax.set_title('Feature Importance')
        ax.grid(True, alpha=0.3, axis='x')
        
        # Add value labels
        for bar, imp in zip(bars, importance):
            ax.text(bar.get_width() - 0.02, bar.get_y() + bar.get_height()/2,
                   f'{imp:.2f}', ha='right', va='center', color='white', fontweight='bold')
        
        plt.tight_layout()
        
        # Convert to base64
        buf = io.BytesIO()
        fig.savefig(buf, format='png', dpi=100, bbox_inches='tight')
        plt.close(fig)
        buf.seek(0)
        image_base64 = base64.b64encode(buf.getvalue()).decode('utf-8')
        buf.close()
        
        return jsonify({
            "plot": f"data:image/png;base64,{image_base64}",
            "features": features,
            "importance": importance
        })
    except Exception as e:
        print(f"Error in feature_importance_chart: {e}")
        return jsonify({"error": str(e)}), 500

# ========== SYSTEM HEALTH ==========
@app.route('/api/system/health')
def system_health():
    """System health check"""
    health_status = {
        "timestamp": datetime.now().isoformat(),
        "status": "healthy",
        "components": {}
    }
    
    # Check database
    try:
        db = SessionLocal()
        count = db.query(func.count(DetectionEvent.id)).scalar() or 0
        latest = db.query(DetectionEvent.timestamp).order_by(
            DetectionEvent.timestamp.desc()
        ).first()
        db.close()
        
        health_status["components"]["database"] = {
            "status": "healthy",
            "detections": count,
            "latest_detection": latest[0].isoformat() if latest and latest[0] else None,
            "size_mb": os.path.getsize("aviation_ids.db") / (1024 * 1024) if os.path.exists("aviation_ids.db") else 0
        }
    except Exception as e:
        health_status["components"]["database"] = {
            "status": "unhealthy",
            "error": str(e)
        }
        health_status["status"] = "degraded"
    
    # Check FastAPI
    try:
        response = requests.get("http://127.0.0.1:8001/health", timeout=2)
        if response.status_code == 200:
            health_status["components"]["detection_api"] = {
                "status": "healthy",
                "response_time": response.elapsed.total_seconds()
            }
        else:
            health_status["components"]["detection_api"] = {
                "status": "unhealthy",
                "error": f"HTTP {response.status_code}"
            }
            health_status["status"] = "degraded"
    except Exception as e:
        health_status["components"]["detection_api"] = {
            "status": "unhealthy",
            "error": str(e)
        }
        health_status["status"] = "degraded"
    
    # Check OpenSky
    health_status["components"]["opensky"] = {
        "status": "available" if OPENSKY_AVAILABLE else "unavailable"
    }
    
    # Check real-time detection
    health_status["components"]["real_time_detection"] = {
        "status": "running" if is_detection_running else "stopped",
        "last_activity": last_detection_time.isoformat() if last_detection_time else None
    }
    
    return jsonify(health_status)

# ========== MAIN EXECUTION ==========
if __name__ == "__main__":
    print("🚀 ENHANCED AVIATION IDS DASHBOARD")
    print("=" * 60)
    print("✨ Features:")
    print("   ✅ Database-backed analytics")
    print("   ✅ Real-time aircraft detection")
    print("   ✅ Human feedback system")
    print("   ✅ System health monitoring")
    print("   ✅ Real aircraft data from OpenSky")
    print("=" * 60)
    print("🌐 Dashboard: http://127.0.0.1:5000")
    print("🔗 API Server: http://127.0.0.1:8001")
    print("📊 API Documentation: http://127.0.0.1:8001/docs")
    print("=" * 60)
    print("\n🔧 Available test endpoints:")
    print("   GET  /api/test/connection     - Test FastAPI connection")
    print("   GET  /api/test/detection      - Test single detection")
    print("   GET  /api/populate/demo       - Add demo data")
    print("   POST /api/detection/control   - Start/stop real-time detection")
    print("   GET  /api/debug/database      - View database contents")
    print("=" * 60)
    
    # Run Flask server
    app.run(host='127.0.0.1', port=5000, debug=True, use_reloader=False)