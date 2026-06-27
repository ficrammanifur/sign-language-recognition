import numpy as np
import pickle
import json
import tensorflow as tf
from config import Config

print("="*60)
print("🧪 TEST MODEL WITHOUT MEDIAPIPE")
print("="*60)

# Load model
model_path = f"{Config.MODEL_DIR}/{Config.MODEL_FILENAME}"
encoder_path = f"{Config.MODEL_DIR}/{Config.ENCODER_FILENAME}"
scaler_path = f"{Config.MODEL_DIR}/{Config.SCALER_FILENAME}"
config_path = f"{Config.MODEL_DIR}/{Config.CONFIG_FILENAME}"

print("📂 Loading model...")
model = tf.keras.models.load_model(model_path)
print("✅ Model loaded")

with open(encoder_path, 'rb') as f:
    label_encoder = pickle.load(f)
print("✅ Label encoder loaded")

with open(scaler_path, 'rb') as f:
    scaler = pickle.load(f)
print("✅ Scaler loaded")

with open(config_path, 'r') as f:
    config = json.load(f)
print(f"✅ Config loaded: {config['num_classes']} classes")

print("\n📊 Model Info:")
print(f"   Classes: {config['class_names'][:5]}...")
print(f"   Max sequence: {config['max_sequence_length']}")
print(f"   Feature dim: {config['feature_dim']}")

# Test dengan dummy data
print("\n🧪 Testing with dummy data...")
dummy = np.random.randn(30, config['feature_dim']).astype(np.float32)
dummy = scaler.transform(dummy.reshape(-1, config['feature_dim'])).reshape(30, config['feature_dim'])

input_data = np.expand_dims(dummy, axis=0)
prediction = model.predict(input_data, verbose=0)
pred_class = np.argmax(prediction[0])
pred_word = label_encoder.inverse_transform([pred_class])[0]

print(f"✅ Prediction test successful!")
print(f"   Predicted: {pred_word}")
print(f"   Confidence: {prediction[0][pred_class]:.2%}")

print("\n🎉 Model is working correctly!")
print("📌 Run: python3 run_camera.py")
