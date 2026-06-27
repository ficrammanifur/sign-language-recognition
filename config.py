# config.py
import os

class Config:
    """Configuration for Sign Language Recognition"""
    
    # Data
    FEATURE_DIM = 1659
    MAX_SEQUENCE_LENGTH = 30
    BATCH_SIZE = 32
    
    # Model
    LSTM_UNITS = [128, 96]
    DROPOUT_RATES = [0.3, 0.3, 0.5, 0.4, 0.3]
    LEARNING_RATE = 0.0005
    EPOCHS = 150
    
    # Training
    TEST_SIZE = 0.15
    RANDOM_STATE = 42
    PATIENCE = 20
    
    # Paths
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    MODEL_DIR = os.path.join(BASE_DIR, 'models')
    DATA_DIR = os.path.join(BASE_DIR, 'data')
    OUTPUT_DIR = os.path.join(BASE_DIR, 'outputs')
    
    # Files - UPDATE WITH YOUR FILENAMES
    MODEL_FILENAME = 'sign_language_final.h5'  # ← GANTI
    TFLITE_FILENAME = 'sign_language_final.tflite'  # ← GANTI
    ENCODER_FILENAME = 'label_encoder_final.pkl'  # ← GANTI
    SCALER_FILENAME = 'scaler_final.pkl'  # ← GANTI
    CONFIG_FILENAME = 'model_config_final.json'  # ← GANTI
    
    # MediaPipe
    MP_MODEL_COMPLEXITY = 1
    MP_MIN_DETECTION_CONFIDENCE = 0.5
    MP_MIN_TRACKING_CONFIDENCE = 0.5
    
    @classmethod
    def ensure_dirs(cls):
        """Create necessary directories"""
        for dir_path in [cls.MODEL_DIR, cls.DATA_DIR, cls.OUTPUT_DIR]:
            os.makedirs(dir_path, exist_ok=True)