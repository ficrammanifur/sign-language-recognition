# test_camera.py
import cv2
import numpy as np
import pickle
import json
import tensorflow as tf
from src.predictor import SignLanguagePredictor
from config import Config

def test_camera():
    print("="*60)
    print("🎥 TEST CAMERA & MODEL")
    print("="*60)
    
    # Load model
    model_dir = Config.MODEL_DIR
    model_path = f"{model_dir}/{Config.MODEL_FILENAME}"
    encoder_path = f"{model_dir}/{Config.ENCODER_FILENAME}"
    scaler_path = f"{model_dir}/{Config.SCALER_FILENAME}"
    config_path = f"{model_dir}/{Config.CONFIG_FILENAME}"
    
    # Check files
    files = [model_path, encoder_path, scaler_path, config_path]
    for f in files:
        if not os.path.exists(f):
            print(f"❌ File not found: {f}")
            return
    
    # Initialize predictor
    predictor = SignLanguagePredictor(
        model_path=model_path,
        encoder_path=encoder_path,
        scaler_path=scaler_path,
        config_path=config_path
    )
    
    # Check camera
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ Camera not found!")
        return
    
    print("✅ Camera found! Testing...")
    ret, frame = cap.read()
    if ret:
        print(f"✅ Frame captured: {frame.shape}")
    
    cap.release()
    
    print("\n✅ All systems ready!")
    print("📌 Run: python main.py --mode predict --camera 0")

if __name__ == "__main__":
    import os
    test_camera()