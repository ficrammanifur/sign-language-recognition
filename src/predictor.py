import cv2
import numpy as np
import pickle
import json
import tensorflow as tf
from collections import deque, Counter
import time
import os

class SignLanguagePredictor:
    """Real-time Sign Language Recognition - No MediaPipe"""
    
    def __init__(self, model_path, encoder_path, scaler_path, config_path):
        print("🔍 Loading model...")
        self.model = tf.keras.models.load_model(model_path)
        print("✅ Model loaded")
        
        with open(encoder_path, 'rb') as f:
            self.label_encoder = pickle.load(f)
        print("✅ Label encoder loaded")
        
        with open(scaler_path, 'rb') as f:
            self.scaler = pickle.load(f)
        print("✅ Scaler loaded")
        
        with open(config_path, 'r') as f:
            self.config = json.load(f)
        print("✅ Config loaded")
        
        self.max_len = self.config.get('max_sequence_length', 30)
        self.feature_dim = self.config.get('feature_dim', 1659)
        self.class_names = self.config.get('class_names', [])
        
        self.frame_buffer = deque(maxlen=self.max_len)
        self.prediction_history = deque(maxlen=10)
        
        print(f"\n📊 Model ready for {len(self.class_names)} classes!")
        print("⚠️ Running WITHOUT MediaPipe (using simple features)")
    
    def extract_features_from_frame(self, frame):
        """Extract simple features using OpenCV only"""
        try:
            # Convert to grayscale
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            
            # Resize to consistent size
            resized = cv2.resize(gray, (64, 64))
            
            # Normalize
            features = resized.flatten() / 255.0
            
            # Pad/truncate to feature_dim
            if len(features) < self.feature_dim:
                padded = np.zeros(self.feature_dim)
                padded[:len(features)] = features
                features = padded
            elif len(features) > self.feature_dim:
                features = features[:self.feature_dim]
            
            return features.astype(np.float32)
        except Exception as e:
            print(f"⚠️ Feature extraction error: {e}")
            return np.zeros(self.feature_dim, dtype=np.float32)
    
    def process_frame(self, frame):
        """Process frame and extract features"""
        features = self.extract_features_from_frame(frame)
        return frame, features
    
    def predict(self, sequence):
        try:
            if isinstance(sequence, list):
                sequence = np.array(sequence)
            
            if len(sequence.shape) != 2:
                return {'success': False, 'error': 'Invalid shape'}
            
            # Ensure correct feature dimension
            if sequence.shape[1] != self.feature_dim:
                if sequence.shape[1] < self.feature_dim:
                    padded = np.zeros((sequence.shape[0], self.feature_dim))
                    padded[:, :sequence.shape[1]] = sequence
                    sequence = padded
                else:
                    sequence = sequence[:, :self.feature_dim]
            
            # Pad/truncate to max_len
            if sequence.shape[0] < self.max_len:
                padded = np.zeros((self.max_len, sequence.shape[1]), dtype=np.float32)
                padded[self.max_len - sequence.shape[0]:] = sequence
                sequence = padded
            elif sequence.shape[0] > self.max_len:
                idx = np.linspace(0, sequence.shape[0]-1, self.max_len).astype(int)
                sequence = sequence[idx]
            
            # Normalize
            reshaped = sequence.reshape(-1, self.feature_dim)
            try:
                normalized = self.scaler.transform(reshaped)
            except:
                # Fallback normalization
                normalized = (reshaped - np.mean(reshaped, axis=0)) / (np.std(reshaped, axis=0) + 1e-8)
            
            normalized = normalized.reshape(self.max_len, self.feature_dim)
            
            # Predict
            input_data = np.expand_dims(normalized, axis=0).astype(np.float32)
            prediction = self.model.predict(input_data, verbose=0)[0]
            
            # Top 3 predictions
            top_indices = np.argsort(prediction)[::-1]
            top_3 = [(self.label_encoder.inverse_transform([idx])[0], float(prediction[idx])) 
                     for idx in top_indices[:3]]
            
            return {
                'success': True,
                'predicted_word': top_3[0][0],
                'confidence': top_3[0][1],
                'top_3': top_3
            }
        except Exception as e:
            return {'success': False, 'error': str(e)}
    
    def run_camera(self, camera_id=0):
        print("\n🎥 Starting camera (SIMPLE MODE)...")
        print("📌 Press 'q' to quit, 'r' to reset, 's' to save")
        print("-" * 50)
        print("⚠️ Using simple grayscale features (no MediaPipe)")
        
        cap = cv2.VideoCapture(camera_id)
        if not cap.isOpened():
            print("❌ Cannot open camera!")
            return
        
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        
        frame_count = 0
        fps = 0
        last_time = time.time()
        self.frame_buffer.clear()
        self.prediction_history.clear()
        
        while True:
            ret, frame = cap.read()
            if not ret:
                print("❌ Failed to capture frame")
                break
            
            frame = cv2.flip(frame, 1)
            processed_frame, features = self.process_frame(frame)
            
            if len(features) > 0 and not np.all(features == 0):
                self.frame_buffer.append(features)
            
            # FPS counter
            frame_count += 1
            if time.time() - last_time > 1:
                fps = frame_count
                frame_count = 0
                last_time = time.time()
            
            # Display info
            cv2.putText(processed_frame, f'FPS: {fps}', (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(processed_frame, f'Frames: {len(self.frame_buffer)}/{self.max_len}',
                       (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            cv2.putText(processed_frame, 'SIMPLE MODE - NO MEDIAPIPE', (10, 90),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2)
            
            # Make prediction
            if len(self.frame_buffer) == self.max_len:
                result = self.predict(list(self.frame_buffer))
                if result['success']:
                    word = result['predicted_word']
                    confidence = result['confidence']
                    self.prediction_history.append(word)
                    
                    # Smooth prediction
                    if len(self.prediction_history) > 3:
                        most_common = Counter(self.prediction_history).most_common(1)[0][0]
                        display_word = most_common
                    else:
                        display_word = word
                    
                    color = (0, 255, 0) if confidence > 0.7 else (0, 165, 255) if confidence > 0.4 else (0, 0, 255)
                    
                    # Display prediction
                    cv2.putText(processed_frame, display_word.upper(), (10, 150),
                               cv2.FONT_HERSHEY_SIMPLEX, 2, color, 4)
                    
                    # Confidence bar
                    bar_x, bar_y = 10, 200
                    bar_width, bar_height = 300, 30
                    cv2.rectangle(processed_frame, (bar_x, bar_y),
                                 (bar_x + bar_width, bar_y + bar_height),
                                 (50, 50, 50), -1)
                    fill_width = int(bar_width * confidence)
                    cv2.rectangle(processed_frame, (bar_x, bar_y),
                                 (bar_x + fill_width, bar_y + bar_height), color, -1)
                    cv2.putText(processed_frame, f'{confidence:.1%}',
                               (bar_x + 5, bar_y + 22),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                    
                    # Top 3 predictions
                    y_pos = 260
                    cv2.putText(processed_frame, 'Top 3:', (10, y_pos),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 2)
                    for i, (w, c) in enumerate(result['top_3']):
                        y_pos += 30
                        color = (0, 255, 0) if i == 0 else (255, 255, 255)
                        cv2.putText(processed_frame, f'{i+1}. {w}: {c:.1%}',
                                   (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            else:
                cv2.putText(processed_frame, 'Collecting frames...',
                           (10, 150), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            
            # Controls
            cv2.putText(processed_frame, 'q:quit r:reset s:save',
                       (10, processed_frame.shape[0] - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 2)
            
            cv2.imshow('Sign Language Recognition', processed_frame)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                print("👋 Quitting...")
                break
            elif key == ord('r'):
                self.frame_buffer.clear()
                self.prediction_history.clear()
                print("🔄 Reset!")
            elif key == ord('s') and len(self.frame_buffer) == self.max_len:
                timestamp = int(time.time())
                filename = f'gesture_{timestamp}.npy'
                np.save(filename, np.array(list(self.frame_buffer)))
                print(f"💾 Saved to {filename}")
        
        cap.release()
        cv2.destroyAllWindows()
    
    def predict_from_file(self, file_path):
        try:
            sequence = np.load(file_path)
            return self.predict(sequence)
        except Exception as e:
            return {'success': False, 'error': str(e)}
    
    def get_available_classes(self):
        return self.class_names
