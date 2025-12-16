# db_manager.py - Database management utilities for Aviation IDS

from sqlalchemy.orm import Session
from sqlalchemy import func, desc, and_
from datetime import datetime, timedelta
import pandas as pd
from typing import List, Dict, Optional, Any
import json
import traceback

from database import (
    DetectionEvent, ModelPerformance, AdversarialTest, 
    SystemMetrics, AircraftProfile, ThreatIntelligence,
    SessionLocal, init_db, engine
)


class DatabaseManager:
    """Manager class for database operations"""
    
    def __init__(self, session: Session = None):
        self.session = session or SessionLocal()
    
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
    
    def close(self):
        """Close the database session"""
        if self.session:
            self.session.close()
    
    # ========== DetectionEvent Operations ==========
    
    def create_detection(self, detection_data: Dict[str, Any]) -> DetectionEvent:
        """Create a new detection record"""
        try:
            detection = DetectionEvent(**detection_data)
            self.session.add(detection)
            self.session.commit()
            self.session.refresh(detection)
            return detection
        except Exception as e:
            self.session.rollback()
            print(f"❌ Error creating detection: {e}")
            print(traceback.format_exc())
            raise
    
    def get_detection(self, detection_id: int) -> Optional[DetectionEvent]:
        """Get a detection by ID"""
        return self.session.query(DetectionEvent).filter(
            DetectionEvent.id == detection_id
        ).first()
    
    def get_detections(
        self, 
        limit: int = 100,
        offset: int = 0,
        start_time: datetime = None,
        end_time: datetime = None,
        is_anomaly: bool = None,
        min_score: float = None
    ) -> List[DetectionEvent]:
        """Get detections with filtering options"""
        query = self.session.query(DetectionEvent)
        
        if start_time:
            query = query.filter(DetectionEvent.timestamp >= start_time)
        if end_time:
            query = query.filter(DetectionEvent.timestamp <= end_time)
        if is_anomaly is not None:
            query = query.filter(DetectionEvent.is_anomaly == is_anomaly)
        if min_score is not None:
            query = query.filter(DetectionEvent.anomaly_score >= min_score)
        
        query = query.order_by(desc(DetectionEvent.timestamp))
        query = query.offset(offset).limit(limit)
        
        return query.all()
    
    def update_detection_feedback(
        self, 
        detection_id: int, 
        is_false_positive: bool, 
        operator_notes: str = None
    ) -> Optional[DetectionEvent]:
        """Update feedback for a detection (for active learning)"""
        detection = self.get_detection(detection_id)
        if detection:
            detection.is_false_positive = is_false_positive
            detection.operator_notes = operator_notes
            detection.feedback_timestamp = datetime.utcnow()
            self.session.commit()
            self.session.refresh(detection)
        return detection
    
    def get_detection_stats(
        self, 
        hours: int = 24
    ) -> Dict[str, Any]:
        """Get detection statistics for the specified period"""
        cutoff_time = datetime.utcnow() - timedelta(hours=hours)
        
        # Total detections
        total = self.session.query(func.count(DetectionEvent.id)).filter(
            DetectionEvent.timestamp >= cutoff_time
        ).scalar()
        
        # Anomalies
        anomalies = self.session.query(func.count(DetectionEvent.id)).filter(
            and_(
                DetectionEvent.timestamp >= cutoff_time,
                DetectionEvent.is_anomaly == True
            )
        ).scalar()
        
        # False positives
        false_positives = self.session.query(func.count(DetectionEvent.id)).filter(
            and_(
                DetectionEvent.timestamp >= cutoff_time,
                DetectionEvent.is_anomaly == True,
                DetectionEvent.is_false_positive == True
            )
        ).scalar()
        
        # Average score
        avg_score = self.session.query(func.avg(DetectionEvent.anomaly_score)).filter(
            DetectionEvent.timestamp >= cutoff_time
        ).scalar() or 0.0
        
        # Model usage
        model_counts = self.session.query(
            DetectionEvent.model_used, 
            func.count(DetectionEvent.id)
        ).filter(
            DetectionEvent.timestamp >= cutoff_time
        ).group_by(DetectionEvent.model_used).all()
        
        model_usage = {model: count for model, count in model_counts}
        
        return {
            "total_detections": total,
            "anomalies": anomalies,
            "false_positives": false_positives,
            "anomaly_rate": (anomalies / total * 100) if total > 0 else 0.0,
            "false_positive_rate": (false_positives / anomalies * 100) if anomalies > 0 else 0.0,
            "average_score": float(avg_score),
            "model_usage": model_usage,
            "period_hours": hours
        }
    
    # ========== ModelPerformance Operations ==========
    
    def save_model_performance(self, metrics: Dict[str, Any]) -> ModelPerformance:
        """Save model performance metrics"""
        performance = ModelPerformance(**metrics)
        self.session.add(performance)
        self.session.commit()
        self.session.refresh(performance)
        return performance
    
    def get_latest_model_performance(self, model_name: str) -> Optional[ModelPerformance]:
        """Get the latest performance metrics for a model"""
        return self.session.query(ModelPerformance).filter(
            ModelPerformance.model_name == model_name
        ).order_by(desc(ModelPerformance.timestamp)).first()
    
    def get_model_performance_history(
        self, 
        model_name: str, 
        limit: int = 50
    ) -> List[ModelPerformance]:
        """Get performance history for a model"""
        return self.session.query(ModelPerformance).filter(
            ModelPerformance.model_name == model_name
        ).order_by(desc(ModelPerformance.timestamp)).limit(limit).all()
    
    # ========== AdversarialTest Operations ==========
    
    def save_adversarial_test(self, test_data: Dict[str, Any]) -> AdversarialTest:
        """Save adversarial test results"""
        # Convert test_parameters to JSON string if it's a dict
        if 'test_parameters' in test_data and isinstance(test_data['test_parameters'], dict):
            test_data['test_parameters'] = json.dumps(test_data['test_parameters'])
        
        test = AdversarialTest(**test_data)
        self.session.add(test)
        self.session.commit()
        self.session.refresh(test)
        return test
    
    def get_adversarial_tests(
        self, 
        model_name: str = None,
        limit: int = 20
    ) -> List[AdversarialTest]:
        """Get adversarial test results"""
        query = self.session.query(AdversarialTest)
        
        if model_name:
            query = query.filter(AdversarialTest.model_name == model_name)
        
        return query.order_by(desc(AdversarialTest.timestamp)).limit(limit).all()
    
    # ========== AircraftProfile Operations ==========
    
    def update_aircraft_profile(self, flight_data: Dict[str, Any]) -> AircraftProfile:
        """Update or create aircraft profile based on new flight data"""
        icao24 = flight_data.get('icao24')
        if not icao24:
            return None
        
        # Get existing profile or create new
        profile = self.session.query(AircraftProfile).filter(
            AircraftProfile.icao24 == icao24
        ).first()
        
        if not profile:
            profile = AircraftProfile(
                icao24=icao24,
                callsign=flight_data.get('callsign'),
                avg_velocity=flight_data.get('velocity', 0.0),
                avg_altitude=flight_data.get('baro_altitude', 0.0),
                velocity_std=0.0,
                altitude_std=0.0,
                total_detections=1,
                anomaly_count=1 if flight_data.get('is_anomaly') else 0
            )
            self.session.add(profile)
        else:
            # Update running averages (simplified)
            profile.total_detections += 1
            if flight_data.get('is_anomaly'):
                profile.anomaly_count += 1
                profile.last_anomaly = datetime.utcnow()
            
            # Update stats (in production, use proper running average formula)
            profile.avg_velocity = (profile.avg_velocity + flight_data.get('velocity', 0.0)) / 2
            profile.avg_altitude = (profile.avg_altitude + flight_data.get('baro_altitude', 0.0)) / 2
        
        profile.profile_updated = datetime.utcnow()
        self.session.commit()
        self.session.refresh(profile)
        
        return profile
    
    def get_aircraft_profile(self, icao24: str) -> Optional[AircraftProfile]:
        """Get aircraft profile by ICAO24 identifier"""
        return self.session.query(AircraftProfile).filter(
            AircraftProfile.icao24 == icao24
        ).first()
    
    def get_high_risk_aircraft(
        self, 
        anomaly_threshold: float = 0.3,
        min_detections: int = 10
    ) -> List[AircraftProfile]:
        """Get aircraft with high anomaly rates"""
        return self.session.query(AircraftProfile).filter(
            and_(
                AircraftProfile.total_detections >= min_detections,
                AircraftProfile.anomaly_count / AircraftProfile.total_detections >= anomaly_threshold
            )
        ).order_by(
            desc(AircraftProfile.anomaly_count / AircraftProfile.total_detections)
        ).all()
    
    # ========== ThreatIntelligence Operations ==========
    
    def add_threat_intelligence(self, threat_data: Dict[str, Any]) -> ThreatIntelligence:
        """Add new threat intelligence"""
        # Convert related_detection_ids to JSON string if it's a list
        if 'related_detection_ids' in threat_data and isinstance(threat_data['related_detection_ids'], list):
            threat_data['related_detection_ids'] = json.dumps(threat_data['related_detection_ids'])
        
        threat = ThreatIntelligence(**threat_data)
        self.session.add(threat)
        self.session.commit()
        self.session.refresh(threat)
        return threat
    
    def get_active_threats(
        self, 
        threat_level: str = None,
        hours: int = 24
    ) -> List[ThreatIntelligence]:
        """Get recent threats"""
        cutoff_time = datetime.utcnow() - timedelta(hours=hours)
        
        query = self.session.query(ThreatIntelligence).filter(
            ThreatIntelligence.timestamp >= cutoff_time
        )
        
        if threat_level:
            query = query.filter(ThreatIntelligence.threat_level == threat_level)
        
        return query.order_by(desc(ThreatIntelligence.timestamp)).all()
    
    def check_ioc_match(self, flight_data: Dict[str, Any]) -> List[ThreatIntelligence]:
        """Check if flight data matches any known IOCs"""
        matches = []
        
        # Check for known suspicious aircraft
        if flight_data.get('icao24'):
            ioc_query = f"%{flight_data['icao24']}%"
            matches.extend(
                self.session.query(ThreatIntelligence).filter(
                    and_(
                        ThreatIntelligence.ioc_type == 'behavior',
                        ThreatIntelligence.ioc_value.like(ioc_query)
                    )
                ).all()
            )
        
        return matches
    
    # ========== Data Export Operations ==========
    
    def export_to_dataframe(
        self, 
        model_name: str = None,
        start_time: datetime = None,
        end_time: datetime = None
    ) -> pd.DataFrame:
        """Export detections to pandas DataFrame for analysis"""
        query = self.session.query(DetectionEvent)
        
        if model_name:
            query = query.filter(DetectionEvent.model_used == model_name)
        if start_time:
            query = query.filter(DetectionEvent.timestamp >= start_time)
        if end_time:
            query = query.filter(DetectionEvent.timestamp <= end_time)
        
        detections = query.all()
        
        if not detections:
            return pd.DataFrame()
        
        # Convert to dictionary list
        data = [detection.to_dict() for detection in detections]
        
        return pd.DataFrame(data)
    
    def backup_database(self, backup_path: str = "backup.json"):
        """Create a backup of important data"""
        backup_data = {
            "timestamp": datetime.utcnow().isoformat(),
            "detections": [d.to_dict() for d in self.get_detections(limit=1000)],
            "model_performance": [
                p.to_dict() for p in self.session.query(ModelPerformance).order_by(
                    desc(ModelPerformance.timestamp)
                ).limit(100).all()
            ],
            "aircraft_profiles": [
                p.to_dict() for p in self.session.query(AircraftProfile).all()
            ]
        }
        
        with open(backup_path, 'w') as f:
            json.dump(backup_data, f, indent=2, default=str)
        
        print(f"✅ Database backup saved to {backup_path}")
        return backup_path


# Utility functions
def init_database():
    """Initialize the database (create tables)"""
    return init_db()


def get_detection_stats(hours: int = 24) -> Dict[str, Any]:
    """Convenience function to get detection statistics"""
    with DatabaseManager() as db:
        return db.get_detection_stats(hours)


def get_statistics(days: int = 7) -> Dict[str, Any]:
    """Get statistics for the specified period (compatibility function)"""
    hours = days * 24
    return get_detection_stats(hours)


def export_recent_detections(hours: int = 24) -> pd.DataFrame:
    """Convenience function to export recent detections"""
    start_time = datetime.utcnow() - timedelta(hours=hours)
    with DatabaseManager() as db:
        return db.export_to_dataframe(start_time=start_time)


# Singleton instance for easy access
_db_instance = None

def get_db() -> DatabaseManager:
    """Get a database manager instance (singleton pattern)"""
    global _db_instance
    if _db_instance is None:
        _db_instance = DatabaseManager()
    return _db_instance


if __name__ == "__main__":
    # Initialize database
    print("Initializing database...")
    init_database()
    
    # Create a sample detection
    print("\nCreating sample detection...")
    with DatabaseManager() as db:
        sample_detection = {
            "icao24": "A12345",
            "callsign": "SAMP001",
            "velocity": 250.5,
            "baro_altitude": 35000.0,
            "velocity_diff": 5.2,
            "heading_diff": 12.3,
            "anomaly_score": 0.85,
            "model_used": "ensemble",
            "is_anomaly": True,
            "processing_time_ms": 45.2,
            "confidence": 0.92,
            "version": "1.0.0"
        }
        
        detection = db.create_detection(sample_detection)
        print(f"✅ Created detection ID: {detection.id}")
        
        # Get statistics
        stats = db.get_detection_stats(hours=1)
        print(f"\nStatistics (last hour):")
        print(f"  Total detections: {stats['total_detections']}")
        print(f"  Anomalies: {stats['anomalies']}")
        print(f"  Anomaly rate: {stats['anomaly_rate']:.2f}%")
    
    print("\n✅ Database setup and test complete!")