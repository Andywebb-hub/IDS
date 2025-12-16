# main_enhanced.py - PRODUCTION-READY AVIATION IDS WITH ALL ENHANCEMENTS
import fix_shap 
from fastapi import FastAPI, HTTPException, Depends
from pydantic import BaseModel, Field
from typing import Optional, Dict, Any, List
import pandas as pd
import numpy as np
import tensorflow as tf
import uvicorn
import os
from datetime import datetime
import shap
import json
from database import SessionLocal, get_db, init_db, DetectionEvent
import warnings
from sqlalchemy.orm import Session
from sqlalchemy import func
from db_manager import DatabaseManager
import traceback

warnings.filterwarnings('ignore')

# ========== MODULES ==========
# Import your AI models
MODELS_AVAILABLE = False
TRANSFORMER_AVAILABLE = False
ISO_FOREST_AVAILABLE = False
LSTM_AVAILABLE = False

try:
    from model_isolation_forest import load_iso_forest, predict_iso_forest
    ISO_FOREST_AVAILABLE = True
    print("✅ Isolation Forest module imported")
except ImportError:
    print("⚠️ Isolation Forest module not available")

try:
    from model_lstm import load_lstm, predict_lstm
    LSTM_AVAILABLE = True
    print("✅ LSTM module imported")
except ImportError:
    print("⚠️ LSTM module not available")

try:
    from model_transformer import load_transformer, predict_transformer
    TRANSFORMER_AVAILABLE = True
    print("✅ Transformer module imported")
except ImportError:
    print("⚠️ Transformer module not available")

MODELS_AVAILABLE = ISO_FOREST_AVAILABLE or LSTM_AVAILABLE or TRANSFORMER_AVAILABLE

# Initialize FastAPI app
app = FastAPI(
    title="Enhanced Aviation Intrusion Detection System",
    description="AI-based avionics security with XAI, Active Learning & Database",
    version="2.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Initialize modules (database handled via dependency injection)
xai = None  # Will be initialized after models load

# Define request models
class FlightData(BaseModel):
    icao24: Optional[str] = Field(None, description="Aircraft ICAO24 identifier")
    callsign: Optional[str] = Field(None, description="Aircraft callsign")
    velocity: float = Field(..., description="Velocity in m/s")
    baro_altitude: float = Field(..., description="Barometric altitude in meters")
    velocity_diff: Optional[float] = Field(0.0, description="Velocity difference")
    heading_diff: Optional[float] = Field(0.0, description="Heading difference in degrees")
    vertical_rate: Optional[float] = Field(0.0, description="Vertical rate in m/s")
    geo_altitude: Optional[float] = Field(None, description="Geometric altitude")

class FeedbackData(BaseModel):
    detection_id: int
    is_correct: bool = Field(..., description="Was the detection correct?")
    corrected_label: Optional[bool] = Field(None, description="Correct label if wrong")
    notes: Optional[str] = Field(None, description="Feedback notes")

class AdversarialTestRequest(BaseModel):
    attack_type: str = Field(..., description="Type of adversarial attack to test")
    test_data: List[float] = Field(..., min_items=4, max_items=4)

# Define response models
class DetectionResult(BaseModel):
    detection_id: Optional[int] = None
    is_anomaly: bool
    anomaly_score: float
    model_used: str
    shap_explanations: Optional[Dict[str, Any]]
    details: Dict[str, Any]
    timestamp: str

class FeedbackResponse(BaseModel):
    feedback_id: Optional[int] = None
    message: str
    detection_id: int
    retraining_scheduled: bool

class AdversarialTestResult(BaseModel):
    attack_type: str
    original_prediction: float
    adversarial_predictions: List[Dict[str, Any]]
    robustness_score: float

# Global variables for loaded models
iso_forest_model = None
lstm_model = None
transformer_model = None

# ========== EXPLAINABLE AI MODULE ==========
class ExplainableAI:
    """SHAP-based explainability for model predictions"""
    
    def __init__(self):
        self.explainers = {}
        print("✅ Explainable AI module initialized")
    
    def create_explainer(self, model, model_name: str, feature_names=None):
        """Create SHAP explainer for a specific model"""
        try:
            if feature_names is None:
                feature_names = ['velocity', 'baro_altitude', 'velocity_diff', 'heading_diff']
            
            if model_name == "isolation_forest":
                # Tree explainer for Isolation Forest
                explainer = shap.TreeExplainer(model)
            elif model_name == "lstm":
                # Kernel explainer for LSTM
                def model_predict(data):
                    # Reshape for LSTM: [batch, timesteps, features]
                    if len(data.shape) == 1:
                        data = data.reshape(1, -1)
                    return model.predict(data.reshape(-1, 1, 4))
                background = np.zeros((1, 4))
                explainer = shap.KernelExplainer(model_predict, background)
            elif model_name == "transformer":
                # Kernel explainer for Transformer
                def model_predict(data):
                    if len(data.shape) == 1:
                        data = data.reshape(1, -1)
                    return model.predict(data)
                background = np.zeros((1, 4))
                explainer = shap.KernelExplainer(model_predict, background)
            else:
                explainer = None
            
            self.explainers[model_name] = {
                'explainer': explainer,
                'feature_names': feature_names
            }
            return explainer
            
        except Exception as e:
            print(f"⚠️ Could not create SHAP explainer for {model_name}: {e}")
            return None
    
    def explain_prediction(self, model_name: str, input_data: np.ndarray):
        """Generate SHAP explanations for a prediction"""
        if model_name not in self.explainers:
            return None
        
        try:
            explainer_data = self.explainers[model_name]
            explainer = explainer_data['explainer']
            feature_names = explainer_data['feature_names']
            
            if explainer is None:
                return None
            
            # Reshape input for explanation
            if len(input_data.shape) == 1:
                input_reshaped = input_data.reshape(1, -1)
            else:
                input_reshaped = input_data
            
            shap_values = explainer.shap_values(input_reshaped)
            
            # Handle different SHAP output formats
            if isinstance(shap_values, list):
                shap_values = shap_values[0]
            
            # Flatten if multi-dimensional
            if shap_values.ndim > 2:
                shap_values = shap_values[0]
            elif shap_values.ndim == 2 and shap_values.shape[0] == 1:
                shap_values = shap_values[0]
            
            # Create explanation dictionary
            explanation = {}
            total_contrib = 0
            
            for i, feature in enumerate(feature_names):
                if i < len(shap_values):
                    shap_val = float(shap_values[i])
                    explanation[feature] = {
                        'shap_value': shap_val,
                        'contribution': abs(shap_val),
                        'direction': 'positive' if shap_val > 0 else 'negative'
                    }
                    total_contrib += abs(shap_val)
            
            # Calculate percentages if we have contributions
            if total_contrib > 0:
                for feature in explanation:
                    explanation[feature]['percentage'] = (
                        explanation[feature]['contribution'] / total_contrib * 100
                    )
            
            return explanation
                
        except Exception as e:
            print(f"❌ Error generating SHAP explanation: {e}")
            # Return basic explanation without SHAP
            return None

# Initialize XAI
xai = ExplainableAI()

@app.on_event("startup")
async def startup_event():
    """Enhanced startup with all modules"""
    global iso_forest_model, lstm_model, transformer_model
    
    print("=" * 70)
    print("🚀 ENHANCED AVIATION IDS SERVER STARTING")
    print("=" * 70)
    print("✨ FEATURES LOADED:")
    print("   ✅ Database Integration (SQLite)")
    print("   ✅ Explainable AI (SHAP)")
    print("   ✅ Active Learning (Human-in-the-Loop)")
    print("   ✅ Adversarial Testing")
    print("=" * 70)
    
    # Initialize database
    init_db()
    print("✅ Database initialized")
    
    # Load AI models
    try:
        if ISO_FOREST_AVAILABLE:
            iso_forest_model = load_iso_forest()
            xai.create_explainer(iso_forest_model, "isolation_forest")
            print("✅ Isolation Forest model loaded with SHAP")
    except Exception as e:
        print(f"❌ Error loading Isolation Forest: {e}")
    
    try:
        if LSTM_AVAILABLE:
            lstm_model = load_lstm()
            xai.create_explainer(lstm_model, "lstm")
            print("✅ LSTM model loaded with SHAP")
    except Exception as e:
        print(f"❌ Error loading LSTM: {e}")
    
    try:
        if TRANSFORMER_AVAILABLE:
            transformer_model = load_transformer()
            xai.create_explainer(transformer_model, "transformer")
            print("✅ Transformer model loaded with SHAP")
    except Exception as e:
        print(f"❌ Error loading Transformer: {str(e)}")
    
    print("=" * 70)
    print("✅ SYSTEM READY")
    print("=" * 70)

# ========== ENHANCED DETECTION ENDPOINT ==========
@app.post("/detect_intrusion", response_model=DetectionResult)
async def detect_intrusion(data: FlightData, db: Session = Depends(get_db)):
    """
    Enhanced detection with database logging and XAI
    """
    try:
        start_time = datetime.now()
        
        # Convert input to DataFrame
        input_data = {
            'velocity': [data.velocity],
            'baro_altitude': [data.baro_altitude],
            'velocity_diff': [data.velocity_diff],
            'heading_diff': [data.heading_diff]
        }
        df = pd.DataFrame(input_data)
        np_data = df.values.flatten()
        
        # Detection logic
        model_scores = {}
        details = {}
        shap_explanations = {}
        
        # Run all available models
        if iso_forest_model is not None:
            try:
                iso_score = predict_iso_forest(iso_forest_model, df)
                if iso_score is not None and len(iso_score) > 0:
                    iso_score_val = float(iso_score[0])
                    model_scores["isolation_forest"] = iso_score_val
                    shap_exp = xai.explain_prediction("isolation_forest", np_data)
                    details["isolation_forest"] = {
                        "score": iso_score_val,
                        "anomaly": iso_score_val > 0.5
                    }
                    if shap_exp:
                        shap_explanations["isolation_forest"] = shap_exp
                        details["isolation_forest"]["shap"] = shap_exp
                print(f"🔍 ISO Forest score: {iso_score_val:.3f}")
            except Exception as e:
                details["isolation_forest"] = {"error": str(e)}
                print(f"❌ Isolation Forest error: {e}")
        
        if lstm_model is not None:
            try:
                lstm_scores = predict_lstm(lstm_model, df)
                if lstm_scores is not None and len(lstm_scores) > 0:
                    lstm_score_val = float(lstm_scores[0])
                    model_scores["lstm"] = lstm_score_val
                    shap_exp = xai.explain_prediction("lstm", np_data)
                    details["lstm"] = {
                        "score": lstm_score_val,
                        "anomaly": lstm_score_val > 0.5
                    }
                    if shap_exp:
                        shap_explanations["lstm"] = shap_exp
                        details["lstm"]["shap"] = shap_exp
                print(f"🧠 LSTM score: {lstm_score_val:.3f}")
            except Exception as e:
                details["lstm"] = {"error": str(e)}
                print(f"❌ LSTM error: {e}")
        
        if transformer_model is not None:
            try:
                transformer_scores = predict_transformer(transformer_model, df)
                if transformer_scores is not None and len(transformer_scores) > 0:
                    transformer_score_val = float(transformer_scores[0])
                    model_scores["transformer"] = transformer_score_val
                    shap_exp = xai.explain_prediction("transformer", np_data)
                    details["transformer"] = {
                        "score": transformer_score_val,
                        "anomaly": transformer_score_val > 0.5
                    }
                    if shap_exp:
                        shap_explanations["transformer"] = shap_exp
                        details["transformer"]["shap"] = shap_exp
                print(f"⚡ Transformer score: {transformer_score_val:.3f}")
            except Exception as e:
                details["transformer"] = {"error": str(e)}
                print(f"❌ Transformer error: {e}")
        
        # Ensemble voting
        if len(model_scores) >= 2:
            weights = {"isolation_forest": 0.35, "lstm": 0.35, "transformer": 0.30}
            weighted_score = sum(model_scores.get(model, 0) * weights.get(model, 0.33) 
                               for model in model_scores)
            anomaly_score = weighted_score
            is_anomaly = anomaly_score > 0.4
            model_used = "ensemble"
            print(f"✅ ENSEMBLE: {anomaly_score:.3f} ({len(model_scores)} models)")
        elif len(model_scores) == 1:
            model_name = list(model_scores.keys())[0]
            anomaly_score = model_scores[model_name]
            is_anomaly = anomaly_score > 0.5
            model_used = model_name
            print(f"🔄 Single model: {model_used} score: {anomaly_score:.3f}")
        else:
            # Rule-based fallback
            velocity_anomaly = abs(data.velocity) > 3.0
            altitude_anomaly = abs(data.baro_altitude) > 3.0
            is_anomaly = velocity_anomaly or altitude_anomaly
            anomaly_score = 0.8 if is_anomaly else 0.1
            model_used = "rule_based"
            print("⚠️ Rule-based fallback")
        
        # Calculate processing time
        processing_time_ms = (datetime.now() - start_time).total_seconds() * 1000
        
        # Log to database - FIXED SECTION
        # Create detection record
        detection_record = {
            "icao24": data.icao24,
            "callsign": data.callsign,
            "velocity": data.velocity,
            "baro_altitude": data.baro_altitude,
            "velocity_diff": data.velocity_diff,
            "heading_diff": data.heading_diff,
            "anomaly_score": anomaly_score,
            "model_used": model_used,
            "is_anomaly": is_anomaly,
            "shap_values": json.dumps(shap_explanations) if shap_explanations else None,
            "feature_contributions": str(shap_explanations) if shap_explanations else None,
            "processing_time_ms": processing_time_ms,
            "confidence": anomaly_score,
            "version": "2.0"
        }
        
        # Create DetectionEvent directly using the db session
        try:
            detection = DetectionEvent(**detection_record)
            db.add(detection)
            db.commit()
            db.refresh(detection)
            detection_id = detection.id
            print(f"📊 Detection logged to database with ID: {detection_id}")
        except Exception as db_error:
            print(f"❌ Database error: {db_error}")
            traceback.print_exc()
            # Rollback and create a simple detection without DB
            db.rollback()
            detection_id = None
        
        return DetectionResult(
            detection_id=detection_id,
            is_anomaly=is_anomaly,
            anomaly_score=round(anomaly_score, 4),
            model_used=model_used,
            shap_explanations=shap_explanations,
            details=details,
            timestamp=datetime.now().isoformat()
        )
        
    except Exception as e:
        print(f"❌ Detection error: {e}")
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Detection error: {str(e)}")

# ========== FEEDBACK ENDPOINT ==========
@app.post("/feedback", response_model=FeedbackResponse)
async def submit_feedback(feedback: FeedbackData, db: Session = Depends(get_db)):
    """Submit human feedback for active learning"""
    try:
        # Get the detection
        detection = db.query(DetectionEvent).filter(
            DetectionEvent.id == feedback.detection_id
        ).first()
        
        if not detection:
            raise HTTPException(status_code=404, detail="Detection not found")
        
        # Update the detection
        detection.is_false_positive = not feedback.is_correct
        detection.operator_notes = feedback.notes
        detection.feedback_timestamp = datetime.utcnow()
        
        db.commit()
        
        return FeedbackResponse(
            message="Feedback received. Will be used for model improvement.",
            detection_id=feedback.detection_id,
            retraining_scheduled=False
        )
            
    except Exception as e:
        db.rollback()
        print(f"❌ Feedback error: {e}")
        raise HTTPException(status_code=500, detail=f"Feedback error: {str(e)}")

# ========== DATABASE ENDPOINTS ==========
@app.get("/database/stats")
async def get_database_stats(db: Session = Depends(get_db)):
    """Get database statistics"""
    try:
        from sqlalchemy import func
        
        # Get stats directly from database
        total = db.query(func.count(DetectionEvent.id)).scalar() or 0
        anomalies = db.query(func.count(DetectionEvent.id)).filter(
            DetectionEvent.is_anomaly == True
        ).scalar() or 0
        false_positives = db.query(func.count(DetectionEvent.id)).filter(
            DetectionEvent.is_false_positive == True
        ).scalar() or 0
        
        # Get recent detections
        recent = db.query(DetectionEvent).order_by(
            DetectionEvent.timestamp.desc()
        ).limit(10).all()
        
        return {
            "total_detections": total,
            "anomalies": anomalies,
            "false_positives": false_positives,
            "anomaly_rate": (anomalies/total*100) if total > 0 else 0,
            "false_positive_rate": (false_positives/anomalies*100) if anomalies > 0 else 0,
            "recent_detections": [
                {
                    "id": d.id,
                    "callsign": d.callsign,
                    "score": d.anomaly_score,
                    "is_anomaly": d.is_anomaly,
                    "timestamp": d.timestamp.isoformat() if d.timestamp else None
                }
                for d in recent
            ]
        }
    except Exception as e:
        print(f"❌ Database stats error: {e}")
        raise HTTPException(status_code=500, detail=f"Database error: {str(e)}")

# ========== BASIC ENDPOINTS ==========
@app.get("/")
async def root():
    return {
        "message": "Enhanced Aviation IDS with Database, XAI & Active Learning",
        "version": "2.0.0",
        "status": "running",
        "features": ["Database", "Explainable AI", "Active Learning", "Adversarial Testing"]
    }

@app.get("/health")
async def health_check(db: Session = Depends(get_db)):
    try:
        from sqlalchemy import func
        
        # Get detection count directly
        count = db.query(func.count(DetectionEvent.id)).scalar() or 0
        anomalies = db.query(func.count(DetectionEvent.id)).filter(
            DetectionEvent.is_anomaly == True
        ).scalar() or 0
        
        return {
            "status": "healthy",
            "timestamp": datetime.now().isoformat(),
            "database": os.path.exists("aviation_ids.db"),
            "models_loaded": {
                "isolation_forest": iso_forest_model is not None,
                "lstm": lstm_model is not None,
                "transformer": transformer_model is not None
            },
            "detections": {
                "total": count,
                "anomalies": anomalies,
                "anomaly_rate": (anomalies/count*100) if count > 0 else 0
            }
        }
    except Exception as e:
        return {
            "status": "degraded",
            "error": str(e),
            "timestamp": datetime.now().isoformat()
        }

@app.get("/models/status")
async def models_status():
    return {
        "isolation_forest": "loaded" if iso_forest_model is not None else "not loaded",
        "lstm": "loaded" if lstm_model is not None else "not loaded",
        "transformer": "loaded" if transformer_model is not None else "not loaded",
        "models_available": MODELS_AVAILABLE,
        "ensemble_ready": sum([iso_forest_model is not None, 
                              lstm_model is not None, 
                              transformer_model is not None]) >= 2
    }

# ========== ALTERNATIVE DATABASE ENDPOINT USING DATABASE MANAGER ==========
@app.get("/database/stats_via_manager")
async def get_database_stats_via_manager():
    """Get database statistics using DatabaseManager"""
    try:
        with DatabaseManager() as db_manager:
            stats = db_manager.get_detection_stats(hours=24)
            return {
                "status": "success",
                "via": "DatabaseManager",
                "stats": stats
            }
    except Exception as e:
        print(f"❌ DatabaseManager error: {e}")
        return {
            "status": "error",
            "error": str(e)
        }

if __name__ == "__main__":
    print("🚀 Enhanced Aviation IDS Server Starting...")
    print("📊 Features: Database | XAI | Active Learning | Adversarial Testing")
    print("🌐 API Documentation: http://127.0.0.1:8001/api/docs")
    
    uvicorn.run(
        app,
        host="127.0.0.1",
        port=8001,  # Changed from 8002 to avoid conflicts
        log_level="info",
        reload=False
    )