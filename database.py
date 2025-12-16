# database.py - SQLAlchemy ORM for Aviation IDS - COMPLETE VERSION

from sqlalchemy import create_engine, Column, Integer, Float, String, Boolean, DateTime, Text, ForeignKey
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, relationship
from datetime import datetime
import os
import json

# Get database URL from environment (SQLite for dev, PostgreSQL for prod)
DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///aviation_ids.db")

# Create engine and session
engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False} if "sqlite" in DATABASE_URL else {})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

Base = declarative_base()

class DetectionEvent(Base):
    """Database model for storing intrusion detection events"""
    __tablename__ = 'detections'
    
    id = Column(Integer, primary_key=True, index=True)
    timestamp = Column(DateTime, default=datetime.utcnow, index=True)
    
    # Flight data
    icao24 = Column(String(10), nullable=True)  # Aircraft identifier
    callsign = Column(String(10), nullable=True)
    velocity = Column(Float)
    baro_altitude = Column(Float)
    velocity_diff = Column(Float)
    heading_diff = Column(Float)
    
    # Detection results
    anomaly_score = Column(Float, index=True)
    model_used = Column(String(50))
    is_anomaly = Column(Boolean, index=True)
    
    # Explainable AI features
    shap_values = Column(Text, nullable=True)  # JSON string
    feature_contributions = Column(Text, nullable=True)
    
    # System metadata
    processing_time_ms = Column(Float)
    confidence = Column(Float)
    version = Column(String(20))
    
    # Human feedback for active learning
    is_false_positive = Column(Boolean, default=False)
    operator_notes = Column(Text, nullable=True)
    feedback_timestamp = Column(DateTime, nullable=True)
    
    def to_dict(self):
        """Convert to dictionary for API responses"""
        return {
            "id": self.id,
            "timestamp": self.timestamp.isoformat() if self.timestamp else None,
            "icao24": self.icao24,
            "callsign": self.callsign,
            "velocity": self.velocity,
            "baro_altitude": self.baro_altitude,
            "velocity_diff": self.velocity_diff,
            "heading_diff": self.heading_diff,
            "anomaly_score": self.anomaly_score,
            "model_used": self.model_used,
            "is_anomaly": self.is_anomaly,
            "shap_values": json.loads(self.shap_values) if self.shap_values else None,
            "feature_contributions": self.feature_contributions,
            "processing_time_ms": self.processing_time_ms,
            "confidence": self.confidence,
            "is_false_positive": self.is_false_positive,
            "operator_notes": self.operator_notes,
            "feedback_timestamp": self.feedback_timestamp.isoformat() if self.feedback_timestamp else None
        }


class ModelPerformance(Base):
    """Database model for tracking model performance metrics"""
    __tablename__ = 'model_performance'
    
    id = Column(Integer, primary_key=True, index=True)
    timestamp = Column(DateTime, default=datetime.utcnow, index=True)
    
    # Model identification
    model_name = Column(String(50), index=True)
    model_version = Column(String(20))
    
    # Performance metrics
    accuracy = Column(Float)
    precision = Column(Float)
    recall = Column(Float)
    f1_score = Column(Float)
    roc_auc = Column(Float)
    false_positive_rate = Column(Float)
    false_negative_rate = Column(Float)
    
    # Training info
    training_samples = Column(Integer)
    validation_samples = Column(Integer)
    training_duration_seconds = Column(Float)
    
    # Evaluation details
    evaluation_dataset = Column(String(100))
    evaluation_notes = Column(Text, nullable=True)
    
    def to_dict(self):
        return {
            "id": self.id,
            "timestamp": self.timestamp.isoformat() if self.timestamp else None,
            "model_name": self.model_name,
            "model_version": self.model_version,
            "accuracy": self.accuracy,
            "precision": self.precision,
            "recall": self.recall,
            "f1_score": self.f1_score,
            "roc_auc": self.roc_auc,
            "false_positive_rate": self.false_positive_rate,
            "false_negative_rate": self.false_negative_rate,
            "training_samples": self.training_samples,
            "validation_samples": self.validation_samples,
            "training_duration_seconds": self.training_duration_seconds,
            "evaluation_dataset": self.evaluation_dataset,
            "evaluation_notes": self.evaluation_notes
        }


class AdversarialTest(Base):
    """Database model for storing adversarial testing results"""
    __tablename__ = 'adversarial_tests'
    
    id = Column(Integer, primary_key=True, index=True)
    timestamp = Column(DateTime, default=datetime.utcnow, index=True)
    
    # Test configuration
    test_name = Column(String(100))
    test_type = Column(String(50))  # 'fgsm', 'pgd', 'carlini', 'custom'
    model_name = Column(String(50))
    
    # Attack parameters
    epsilon = Column(Float)  # Perturbation magnitude
    attack_success_rate = Column(Float)
    original_prediction = Column(String(50))
    adversarial_prediction = Column(String(50))
    
    # Performance under attack
    benign_accuracy = Column(Float)
    adversarial_accuracy = Column(Float)
    accuracy_drop = Column(Float)
    
    # Defense results
    defense_applied = Column(Boolean, default=False)
    defense_type = Column(String(50), nullable=True)
    defended_accuracy = Column(Float, nullable=True)
    
    # Additional info
    test_parameters = Column(Text)  # JSON string
    results_summary = Column(Text)
    
    def to_dict(self):
        return {
            "id": self.id,
            "timestamp": self.timestamp.isoformat() if self.timestamp else None,
            "test_name": self.test_name,
            "test_type": self.test_type,
            "model_name": self.model_name,
            "epsilon": self.epsilon,
            "attack_success_rate": self.attack_success_rate,
            "original_prediction": self.original_prediction,
            "adversarial_prediction": self.adversarial_prediction,
            "benign_accuracy": self.benign_accuracy,
            "adversarial_accuracy": self.adversarial_accuracy,
            "accuracy_drop": self.accuracy_drop,
            "defense_applied": self.defense_applied,
            "defense_type": self.defense_type,
            "defended_accuracy": self.defended_accuracy,
            "test_parameters": json.loads(self.test_parameters) if self.test_parameters else None,
            "results_summary": self.results_summary
        }


class SystemMetrics(Base):
    """Database model for tracking system performance metrics"""
    __tablename__ = 'system_metrics'
    
    id = Column(Integer, primary_key=True, index=True)
    timestamp = Column(DateTime, default=datetime.utcnow, index=True)
    
    # System performance
    cpu_percent = Column(Float)
    memory_percent = Column(Float)
    disk_usage_percent = Column(Float)
    network_latency_ms = Column(Float)
    
    # API performance
    api_response_time_ms = Column(Float)
    api_requests_per_minute = Column(Float)
    api_error_rate = Column(Float)
    
    # Model performance
    model_inference_time_ms = Column(Float)
    model_throughput = Column(Float)  # predictions per second
    
    # Database performance
    db_query_time_ms = Column(Float)
    db_size_mb = Column(Float)
    
    def to_dict(self):
        return {
            "id": self.id,
            "timestamp": self.timestamp.isoformat() if self.timestamp else None,
            "cpu_percent": self.cpu_percent,
            "memory_percent": self.memory_percent,
            "disk_usage_percent": self.disk_usage_percent,
            "network_latency_ms": self.network_latency_ms,
            "api_response_time_ms": self.api_response_time_ms,
            "api_requests_per_minute": self.api_requests_per_minute,
            "api_error_rate": self.api_error_rate,
            "model_inference_time_ms": self.model_inference_time_ms,
            "model_throughput": self.model_throughput,
            "db_query_time_ms": self.db_query_time_ms,
            "db_size_mb": self.db_size_mb
        }


class AircraftProfile(Base):
    """Database model for storing aircraft profiles and behavior baselines"""
    __tablename__ = 'aircraft_profiles'
    
    id = Column(Integer, primary_key=True, index=True)
    icao24 = Column(String(10), unique=True, index=True)
    callsign = Column(String(10), nullable=True)
    
    # Behavior statistics
    avg_velocity = Column(Float)
    avg_altitude = Column(Float)
    velocity_std = Column(Float)
    altitude_std = Column(Float)
    
    # Flight patterns
    typical_routes = Column(Text, nullable=True)  # JSON string
    operating_hours = Column(Text, nullable=True)  # JSON string
    
    # Anomaly history
    total_detections = Column(Integer, default=0)
    anomaly_count = Column(Integer, default=0)
    last_anomaly = Column(DateTime, nullable=True)
    
    # Profile metadata
    profile_updated = Column(DateTime, default=datetime.utcnow)
    confidence_score = Column(Float, default=1.0)
    
    def to_dict(self):
        return {
            "id": self.id,
            "icao24": self.icao24,
            "callsign": self.callsign,
            "avg_velocity": self.avg_velocity,
            "avg_altitude": self.avg_altitude,
            "velocity_std": self.velocity_std,
            "altitude_std": self.altitude_std,
            "typical_routes": json.loads(self.typical_routes) if self.typical_routes else None,
            "operating_hours": json.loads(self.operating_hours) if self.operating_hours else None,
            "total_detections": self.total_detections,
            "anomaly_count": self.anomaly_count,
            "last_anomaly": self.last_anomaly.isoformat() if self.last_anomaly else None,
            "profile_updated": self.profile_updated.isoformat() if self.profile_updated else None,
            "confidence_score": self.confidence_score
        }


class ThreatIntelligence(Base):
    """Database model for storing threat intelligence and IOCs"""
    __tablename__ = 'threat_intelligence'
    
    id = Column(Integer, primary_key=True, index=True)
    timestamp = Column(DateTime, default=datetime.utcnow, index=True)
    
    # IOC information
    ioc_type = Column(String(50))  # 'ip', 'domain', 'hash', 'behavior'
    ioc_value = Column(String(500), index=True)
    threat_level = Column(String(20))  # 'low', 'medium', 'high', 'critical'
    
    # Threat details
    threat_name = Column(String(100))
    description = Column(Text)
    mitigation_advice = Column(Text)
    
    # Source and validation
    source = Column(String(100))
    confidence = Column(Float)
    last_seen = Column(DateTime)
    
    # Relationships to detections
    related_detection_ids = Column(Text, nullable=True)  # JSON array of IDs
    
    def to_dict(self):
        return {
            "id": self.id,
            "timestamp": self.timestamp.isoformat() if self.timestamp else None,
            "ioc_type": self.ioc_type,
            "ioc_value": self.ioc_value,
            "threat_level": self.threat_level,
            "threat_name": self.threat_name,
            "description": self.description,
            "mitigation_advice": self.mitigation_advice,
            "source": self.source,
            "confidence": self.confidence,
            "last_seen": self.last_seen.isoformat() if self.last_seen else None,
            "related_detection_ids": json.loads(self.related_detection_ids) if self.related_detection_ids else []
        }


# Create tables
def init_db():
    """Initialize database tables"""
    Base.metadata.create_all(bind=engine)
    print(f"✅ Database initialized at {DATABASE_URL}")
    
    # Check if tables were created
    table_names = Base.metadata.tables.keys()
    print(f"✅ Created tables: {', '.join(table_names)}")
    
    return True


# Dependency to get DB session
def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


if __name__ == "__main__":
    # Initialize database when run directly
    init_db()
    print("✅ Database setup complete!")