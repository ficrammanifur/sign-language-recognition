#!/usr/bin/env python3
import sys
import os
from config import Config

print("="*60)
print("🎥 SIGN LANGUAGE RECOGNITION - SIMPLE MODE")
print("="*60)

# Import predictor simple
from src.predictor_simple import SignLanguagePredictor

def main():
    model_dir = Config.MODEL_DIR
    model_path = f"{model_dir}/{Config.MODEL_FILENAME}"
    encoder_path = f"{model_dir}/{Config.ENCODER_FILENAME}"
    scaler_path = f"{model_dir}/{Config.SCALER_FILENAME}"
    config_path = f"{model_dir}/{Config.CONFIG_FILENAME}"
    
    files = [model_path, encoder_path, scaler_path, config_path]
    missing = [f for f in files if not os.path.exists(f)]
    if missing:
        print("❌ Missing files:")
        for f in missing:
            print(f"   - {f}")
        return
    
    predictor = SignLanguagePredictor(
        model_path=model_path,
        encoder_path=encoder_path,
        scaler_path=scaler_path,
        config_path=config_path
    )
    
    predictor.run_camera(camera_id=0)

if __name__ == "__main__":
    main()
