import cv2
import numpy as np
import pickle
import json
import tensorflow as tf
# Di bagian atas file, ubah import menjadi:
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe import solutions
from collections import deque, Counter
import time
import os

class SignLanguagePredictor:
    """Real-time Sign Language Recognition"""
    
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
        
        self.mp_holistic = mp.solutions.holistic
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles
        
        self.frame_buffer = deque(maxlen=self.max_len)
        self.prediction_history = deque(maxlen=10)
        
        print(f"\n📊 Model ready for {len(self.class_names)} classes!")
    
    def extract_keypoints(self, results):
        face = np.array([[res.x, res.y, res.z] for res in results.face_landmarks.landmark]).flatten() if results.face_landmarks else np.zeros(468*3)
        pose = np.array([[res.x, res.y, res.z] for res in results.pose_landmarks.landmark]).flatten() if results.pose_landmarks else np.zeros(33*3)
        lh = np.array([[res.x, res.y, res.z] for res in results.left_hand_landmarks.landmark]).flatten() if results.left_hand_landmarks else np.zeros(21*3)
        rh = np.array([[res.x, res.y, res.z] for res in results.right_hand_landmarks.landmark]).flatten() if results.right_hand_landmarks else np.zeros(21*3)
        return np.concatenate([face, pose, lh, rh])
    
    def process_frame(self, frame):
        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image.flags.writeable = False
        
        with self.mp_holistic.Holistic(
            static_image_mode=False,
            model_complexity=1,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        ) as holistic:
            results = holistic.process(image)
        
        keypoints = self.extract_keypoints(results)
        
        image.flags.writeable = True
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        
        if results.face_landmarks:
            self.mp_drawing.draw_landmarks(
                image, results.face_landmarks,
                self.mp_holistic.FACEMESH_CONTOURS,
                landmark_drawing_spec=None,
                connection_drawing_spec=self.mp_drawing_styles.get_default_face_mesh_contours_style()
            )
        
        if results.pose_landmarks:
            self.mp_drawing.draw_landmarks(
                image, results.pose_landmarks,
                self.mp_holistic.POSE_CONNECTIONS,
                landmark_drawing_spec=self.mp_drawing_styles.get_default_pose_landmarks_style()
            )
        
        if results.left_hand_landmarks:
            self.mp_drawing.draw_landmarks(
                image, results.left_hand_landmarks,
                self.mp_holistic.HAND_CONNECTIONS,
                self.mp_drawing_styles.get_default_hand_landmarks_style(),
                self.mp_drawing_styles.get_default_hand_connections_style()
            )
        
        if results.right_hand_landmarks:
            self.mp_drawing.draw_landmarks(
                image, results.right_hand_landmarks,
                self.mp_holistic.HAND_CONNECTIONS,
                self.mp_drawing_styles.get_default_hand_landmarks_style(),
                self.mp_drawing_styles.get_default_hand_connections_style()
            )
        
        return image, keypoints
    
    def predict(self, sequence):
        try:
            if isinstance(sequence, list):
                sequence = np.array(sequence)
            
            if sequence.shape[1] != self.feature_dim:
                raise ValueError(f"Feature dimension must be {self.feature_dim}")
            
            if sequence.shape[0] < self.max_len:
                padded = np.zeros((self.max_len, sequence.shape[1]), dtype=np.float32)
                padded[self.max_len - sequence.shape[0]:] = sequence
                sequence = padded
            elif sequence.shape[0] > self.max_len:
                idx = np.linspace(0, sequence.shape[0]-1, self.max_len).astype(int)
                sequence = sequence[idx]
            
            reshaped = sequence.reshape(-1, self.feature_dim)
            normalized = self.scaler.transform(reshaped)
            normalized = normalized.reshape(self.max_len, self.feature_dim)
            
            input_data = np.expand_dims(normalized, axis=0).astype(np.float32)
            prediction = self.model.predict(input_data, verbose=0)[0]
            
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
        print("\n🎥 Starting camera...")
        print("📌 Press 'q' to quit, 'r' to reset, 's' to save")
        print("-" * 50)
        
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
                break
            
            frame = cv2.flip(frame, 1)
            processed_frame, keypoints = self.process_frame(frame)
            
            if len(keypoints) > 0 and not np.all(keypoints == 0):
                self.frame_buffer.append(keypoints)
            
            frame_count += 1
            if time.time() - last_time > 1:
                fps = frame_count
                frame_count = 0
                last_time = time.time()
            
            cv2.putText(processed_frame, f'FPS: {fps}', (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(processed_frame, f'Frames: {len(self.frame_buffer)}/{self.max_len}',
                       (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            
            if len(self.frame_buffer) == self.max_len:
                result = self.predict(list(self.frame_buffer))
                if result['success']:
                    word = result['predicted_word']
                    confidence = result['confidence']
                    self.prediction_history.append(word)
                    
                    color = (0, 255, 0) if confidence > 0.7 else (0, 165, 255) if confidence > 0.4 else (0, 0, 255)
                    
                    cv2.putText(processed_frame, word.upper(), (10, 150),
                               cv2.FONT_HERSHEY_SIMPLEX, 2, color, 4)
                    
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
            
            cv2.putText(processed_frame, 'q:quit r:reset s:save',
                       (10, processed_frame.shape[0] - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 2)
            
            cv2.imshow('Sign Language Recognition', processed_frame)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('r'):
                self.frame_buffer.clear()
                self.prediction_history.clear()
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