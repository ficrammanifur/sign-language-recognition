import tensorflow as tf
from tensorflow.keras import layers, models, callbacks
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    LSTM, Bidirectional, Dense, Dropout,
    BatchNormalization, Input, Masking
)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.regularizers import l2
import numpy as np
import os

def build_lstm_model(
    input_shape: tuple,
    num_classes: int,
    lstm_units: list = [128, 96]
) -> models.Model:
    """
    Build LSTM model for sign language recognition
    
    Args:
        input_shape: (max_len, feature_dim)
        num_classes: Number of classes
        lstm_units: List of LSTM units for each layer
        
    Returns:
        Compiled Keras model
    """
    model = Sequential([
        # Input
        Input(shape=input_shape),
        
        # Masking for padded values
        Masking(mask_value=0.0),
        
        # Layer 1: Bidirectional LSTM
        Bidirectional(LSTM(lstm_units[0], return_sequences=True,
                          dropout=0.3, recurrent_dropout=0.3,
                          kernel_regularizer=l2(0.0005))),
        BatchNormalization(),
        
        # Layer 2: Bidirectional LSTM
        Bidirectional(LSTM(lstm_units[1], return_sequences=False,
                          dropout=0.3, recurrent_dropout=0.3,
                          kernel_regularizer=l2(0.0005))),
        BatchNormalization(),
        
        # Dense layers
        Dense(256, activation='relu', kernel_regularizer=l2(0.0005)),
        BatchNormalization(),
        Dropout(0.5),
        
        Dense(128, activation='relu', kernel_regularizer=l2(0.0005)),
        BatchNormalization(),
        Dropout(0.4),
        
        Dense(64, activation='relu', kernel_regularizer=l2(0.0005)),
        Dropout(0.3),
        
        # Output
        Dense(num_classes, activation='softmax')
    ])
    
    # Compile
    optimizer = Adam(learning_rate=0.0005)
    model.compile(
        optimizer=optimizer,
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model

def build_attention_model(
    input_shape: tuple,
    num_classes: int
) -> models.Model:
    """Build model with Attention layer"""
    from tensorflow.keras import backend as K
    
    class AttentionLayer(layers.Layer):
        def __init__(self, **kwargs):
            super(AttentionLayer, self).__init__(**kwargs)
        
        def build(self, input_shape):
            self.W = self.add_weight(
                name='attention_weight',
                shape=(input_shape[-1], 1),
                initializer='random_normal',
                trainable=True
            )
            self.b = self.add_weight(
                name='attention_bias',
                shape=(input_shape[1], 1),
                initializer='zeros',
                trainable=True
            )
            super(AttentionLayer, self).build(input_shape)
        
        def call(self, x):
            e = K.tanh(K.dot(x, self.W) + self.b)
            e = K.squeeze(e, axis=-1)
            alpha = K.softmax(e)
            alpha = K.expand_dims(alpha, axis=-1)
            context = x * alpha
            context = K.sum(context, axis=1)
            return context
    
    model = Sequential([
        Input(shape=input_shape),
        Masking(mask_value=0.0),
        
        Bidirectional(LSTM(128, return_sequences=True,
                          dropout=0.3, recurrent_dropout=0.3,
                          kernel_regularizer=l2(0.0005))),
        BatchNormalization(),
        
        Bidirectional(LSTM(96, return_sequences=True,
                          dropout=0.3, recurrent_dropout=0.3,
                          kernel_regularizer=l2(0.0005))),
        BatchNormalization(),
        
        LSTM(64, return_sequences=True,
             dropout=0.3, recurrent_dropout=0.3,
             kernel_regularizer=l2(0.0005)),
        BatchNormalization(),
        
        AttentionLayer(),
        
        Dense(256, activation='relu', kernel_regularizer=l2(0.0005)),
        BatchNormalization(),
        Dropout(0.5),
        
        Dense(128, activation='relu', kernel_regularizer=l2(0.0005)),
        Dropout(0.4),
        
        Dense(64, activation='relu', kernel_regularizer=l2(0.0005)),
        Dropout(0.3),
        
        Dense(num_classes, activation='softmax')
    ])
    
    optimizer = Adam(learning_rate=0.0005)
    model.compile(
        optimizer=optimizer,
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model

def get_model_summary(model: models.Model) -> dict:
    """Get model summary information"""
    total_params = model.count_params()
    trainable_params = sum([tf.keras.backend.count_params(w) 
                           for w in model.trainable_weights])
    non_trainable_params = total_params - trainable_params
    
    return {
        'total_params': total_params,
        'trainable_params': trainable_params,
        'non_trainable_params': non_trainable_params,
        'layers': len(model.layers)
    }

def save_model(model: models.Model, path: str, tflite_path: str = None):
    """Save model in H5 and optionally TFLite formats"""
    # Save H5
    model.save(path)
    print(f"✅ Model saved: {path}")
    
    # Save TFLite if path provided
    if tflite_path:
        try:
            converter = tf.lite.TFLiteConverter.from_keras_model(model)
            converter.optimizations = [tf.lite.Optimize.DEFAULT]
            converter.target_spec.supported_ops = [
                tf.lite.OpsSet.TFLITE_BUILTINS,
                tf.lite.OpsSet.SELECT_TF_OPS
            ]
            converter.allow_custom_ops = True
            
            tflite_model = converter.convert()
            
            with open(tflite_path, 'wb') as f:
                f.write(tflite_model)
            
            print(f"✅ TFLite model saved: {tflite_path}")
            
            # Calculate size reduction
            h5_size = os.path.getsize(path) / (1024 * 1024)
            tflite_size = os.path.getsize(tflite_path) / (1024 * 1024)
            print(f"   H5: {h5_size:.2f} MB, TFLite: {tflite_size:.2f} MB")
            print(f"   Reduction: {(1 - tflite_size/h5_size)*100:.1f}%")
            
        except Exception as e:
            print(f"❌ TFLite conversion error: {e}")
