import argparse
import os
import sys
import json
import pickle
import numpy as np
from tensorflow.keras.utils import to_categorical

from config import Config
from src.data_loader import load_dataset, get_dataset_stats
from src.preprocessor import pad_sequences, normalize_features, create_augmented_dataset, split_data
from src.model_builder import build_lstm_model, save_model, get_model_summary
from src.trainer import train_model, evaluate_model, save_training_results
from src.predictor import SignLanguagePredictor
from src.utils import setup_logging, ensure_dir, get_available_cameras

def main():
    parser = argparse.ArgumentParser(description='Sign Language Recognition')
    parser.add_argument('--mode', type=str, default='predict',
                       choices=['train', 'predict', 'test'],
                       help='Mode to run')
    parser.add_argument('--data_path', type=str, default='./data',
                       help='Path to dataset')
    parser.add_argument('--model_path', type=str, default=None,
                       help='Path to model file')
    parser.add_argument('--camera', type=int, default=0,
                       help='Camera ID')
    parser.add_argument('--config', type=str, default='config.json',
                       help='Path to config file')
    
    args = parser.parse_args()
    
    Config.ensure_dirs()
    logger = setup_logging()
    logger.info(f"Running in {args.mode} mode")
    
    if args.mode == 'train':
        run_training(args)
    elif args.mode == 'predict':
        run_prediction(args)
    elif args.mode == 'test':
        run_test(args)

def run_training(args):
    print("\n" + "="*60)
    print("🚀 TRAINING MODE")
    print("="*60)
    
    X, y, class_names = load_dataset(args.data_path)
    if not X:
        print("❌ No data found!")
        return
    
    print("\n📊 Preprocessing...")
    X_padded = pad_sequences(X, max_len=Config.MAX_SEQUENCE_LENGTH)
    X_normalized, scaler = normalize_features(X_padded)
    
    from sklearn.preprocessing import LabelEncoder
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)
    y_one_hot = to_categorical(y_encoded, num_classes=len(class_names))
    
    X_aug, y_aug = create_augmented_dataset(X_normalized, y, target_multiplier=2)
    y_aug_encoded = label_encoder.transform(y_aug)
    y_aug_one_hot = to_categorical(y_aug_encoded, num_classes=len(class_names))
    
    X_train, X_val, y_train, y_val = split_data(
        np.array(X_aug), y_aug_one_hot,
        test_size=Config.TEST_SIZE,
        random_state=Config.RANDOM_STATE
    )
    
    print(f"\n📊 Train: {X_train.shape[0]}, Validation: {X_val.shape[0]}")
    
    print("\n🏗️ Building model...")
    model = build_lstm_model(
        input_shape=(Config.MAX_SEQUENCE_LENGTH, Config.FEATURE_DIM),
        num_classes=len(class_names),
        lstm_units=Config.LSTM_UNITS
    )
    
    model.summary()
    
    config = {'batch_size': Config.BATCH_SIZE, 'epochs': Config.EPOCHS,
              'patience': Config.PATIENCE, 'model_dir': Config.MODEL_DIR}
    
    history, training_time = train_model(model, X_train, y_train, X_val, y_val, config)
    metrics = evaluate_model(model, X_val, y_val, class_names)
    save_training_results(history, metrics, Config.OUTPUT_DIR, model, class_names)
    
    model_path = os.path.join(Config.MODEL_DIR, Config.MODEL_FILENAME)
    tflite_path = os.path.join(Config.MODEL_DIR, Config.TFLITE_FILENAME)
    save_model(model, model_path, tflite_path)
    
    with open(os.path.join(Config.MODEL_DIR, Config.ENCODER_FILENAME), 'wb') as f:
        pickle.dump(label_encoder, f)
    with open(os.path.join(Config.MODEL_DIR, Config.SCALER_FILENAME), 'wb') as f:
        pickle.dump(scaler, f)
    
    config_data = {
        'max_sequence_length': Config.MAX_SEQUENCE_LENGTH,
        'feature_dim': Config.FEATURE_DIM,
        'num_classes': len(class_names),
        'class_names': class_names,
        'validation_accuracy': metrics['val_accuracy'],
        'validation_loss': metrics['val_loss'],
        'training_time': training_time
    }
    with open(os.path.join(Config.MODEL_DIR, Config.CONFIG_FILENAME), 'w') as f:
        json.dump(config_data, f, indent=2)
    
    print("\n🎉 TRAINING COMPLETED!")

def run_prediction(args):
    print("\n" + "="*60)
    print("🎥 PREDICTION MODE")
    print("="*60)
    
    model_dir = Config.MODEL_DIR
    model_path = args.model_path or os.path.join(model_dir, Config.MODEL_FILENAME)
    encoder_path = os.path.join(model_dir, Config.ENCODER_FILENAME)
    scaler_path = os.path.join(model_dir, Config.SCALER_FILENAME)
    config_path = os.path.join(model_dir, Config.CONFIG_FILENAME)
    
    missing = [f for f in [model_path, encoder_path, scaler_path, config_path] if not os.path.exists(f)]
    if missing:
        print("❌ Missing files:", missing)
        print("📌 Train first: python main.py --mode train")
        return
    
    predictor = SignLanguagePredictor(model_path, encoder_path, scaler_path, config_path)
    cameras = get_available_cameras(5)
    if not cameras:
        print("❌ No camera found!")
        return
    
    camera_id = args.camera if args.camera in cameras else cameras[0]
    predictor.run_camera(camera_id=camera_id)

def run_test(args):
    print("\n" + "="*60)
    print("🧪 TEST MODE")
    print("="*60)
    
    model_path = args.model_path or os.path.join(Config.MODEL_DIR, Config.MODEL_FILENAME)
    if not os.path.exists(model_path):
        print(f"❌ Model not found: {model_path}")
        return
    
    if os.path.exists(args.data_path):
        X, y, class_names = load_dataset(args.data_path)
        print(f"\n📊 Loaded {len(X)} test samples")
        
        X_padded = pad_sequences(X, max_len=Config.MAX_SEQUENCE_LENGTH)
        
        with open(os.path.join(Config.MODEL_DIR, Config.SCALER_FILENAME), 'rb') as f:
            scaler = pickle.load(f)
        X_normalized, _ = normalize_features(X_padded, scaler)
        
        with open(os.path.join(Config.MODEL_DIR, Config.ENCODER_FILENAME), 'rb') as f:
            label_encoder = pickle.load(f)
        
        model = tf.keras.models.load_model(model_path)
        y_pred_probs = model.predict(X_normalized, verbose=0)
        y_pred = np.argmax(y_pred_probs, axis=1)
        y_true = label_encoder.transform(y)
        
        from sklearn.metrics import accuracy_score
        acc = accuracy_score(y_true, y_pred)
        print(f"\n📊 Test Accuracy: {acc:.2%}")
        
        for i, class_name in enumerate(class_names):
            mask = (y_true == i)
            if np.sum(mask) > 0:
                print(f"   {class_name}: {np.mean(y_pred[mask] == i):.2%}")

if __name__ == "__main__":
    main()