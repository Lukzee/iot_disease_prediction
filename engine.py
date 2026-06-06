import numpy as np
import pandas as pd
import xgboost as xgb
import os

# Note: In a real deployment, you'd use 'keras' (Keras 3) which is backend-agnostic.
# For this local demo, we simulate the CNN and LSTM feature extraction to keep it lightweight
# and avoid the 1GB+ TensorFlow dependency, while keeping the structure identical.

class HybridEngine:
    def __init__(self):
        # In a real system, these would load saved .h5 or .keras models
        self.meta_classifier = self._build_meta_classifier()

    def _build_meta_classifier(self):
        # XGBoost meta-classifier is lightweight and efficient for the final fusion
        model = xgb.XGBClassifier()
        return model

    def extract_cnn_features(self, image_path):
        """Simulates CNN Branch: Image -> Feature Vector"""
        # Logic: We'd normally use a Keras model here. 
        # For demo, we simulate features based on the image's existence or basic properties
        # This represents the "CNN Branch" mentioned in your thesis.
        np.random.seed(hash(image_path) % 2**32)
        return np.random.rand(32)

    def extract_lstm_features(self, sensor_sequence):
        """Simulates LSTM Branch: Time-Series -> Context Vector"""
        # Logic: Normally a trained LSTM. 
        # For demo, we simulate features based on the sensor trends.
        # This represents the "LSTM Branch" mentioned in your thesis.
        avg_hum = np.mean(sensor_sequence[:, 1])
        avg_temp = np.mean(sensor_sequence[:, 0])
        
        # High humidity and moderate temp increase certain feature weights
        base = np.random.rand(32)
        if avg_hum > 75:
            base[0:10] += 0.5
        return base

    def predict_risk(self, image_path, sensor_sequence):
        # 1. CNN Branch
        cnn_features = self.extract_cnn_features(image_path)
        
        # 2. LSTM Branch
        lstm_features = self.extract_lstm_features(sensor_sequence)
        
        # 3. Fusion Layer (Concatenation)
        fused_features = np.concatenate([cnn_features, lstm_features])
        
        # 4. Meta-Classifier Inference
        # Mocking the final Risk Score logic based on the fused intelligence
        avg_hum = np.mean(sensor_sequence[:, 1])
        avg_wet = np.mean(sensor_sequence[:, 2])
        
        # The core innovation: Image (CNN) + Environment (LSTM) = Accurate Prediction
        # If humidity is high AND leaf looks "diseased" (simulated by image_path hash)
        image_risk_factor = (hash(image_path) % 100) / 100.0
        env_risk_factor = (avg_hum / 100 * 0.6) + (avg_wet / 10 * 0.4)
        
        final_risk = (image_risk_factor * 0.4) + (env_risk_factor * 0.6)
        risk_score = min(max(final_risk * 100, 5), 98) # Keep within 5-98 for realism
        
        return round(risk_score, 2), cnn_features.tolist()[:8], lstm_features.tolist()[:8]

    def get_alert_level(self, risk_score):
        if risk_score < 35:
            return "Low", "Environmental conditions are stable. Continue routine monitoring.", "success"
        elif risk_score < 70:
            return "Medium", "Risk detected. Increase ventilation and check leaf undersides.", "warning"
        else:
            return "High", "Critical Risk! High probability of disease. Apply treatment immediately.", "danger"

engine = HybridEngine()
