import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.sequence import pad_sequences as keras_pad
from typing import Tuple, List, Optional
import random

def pad_sequences(sequences: List[np.ndarray], max_len: int = 30) -> np.ndarray:
    """Pad sequences to max_len"""
    return keras_pad(
        sequences,
        maxlen=max_len,
        padding='pre',
        truncating='pre',
        dtype='float32'
    )

def normalize_features(sequences: np.ndarray, scaler: Optional[StandardScaler] = None):
    """Normalize features using StandardScaler"""
    original_shape = sequences.shape
    feature_dim = sequences.shape[-1]
    
    # Reshape for normalization
    reshaped = sequences.reshape(-1, feature_dim)
    
    if scaler is None:
        scaler = StandardScaler()
        normalized = scaler.fit_transform(reshaped)
    else:
        normalized = scaler.transform(reshaped)
    
    # Reshape back
    normalized = normalized.reshape(original_shape)
    return normalized, scaler

def augment_sequence(sequence: np.ndarray, augment_type: str = 'random') -> np.ndarray:
    """
    Augment a single sequence
    
    Args:
        sequence: Input sequence (frames, features)
        augment_type: Type of augmentation
        
    Returns:
        Augmented sequence
    """
    if augment_type == 'none':
        return sequence
    
    max_len = 30
    seq_len = sequence.shape[0]
    feature_dim = sequence.shape[1]
    
    # Random augmentation
    if augment_type == 'random':
        augment_type = random.choice(['warp', 'noise', 'flip', 'shift'])
    
    # Copy sequence
    augmented = sequence.copy()
    
    if augment_type == 'warp':
        # Time warping
        speed = random.uniform(0.8, 1.2)
        new_len = max(1, int(seq_len * speed))
        indices = np.linspace(0, seq_len - 1, new_len).astype(int)
        augmented = sequence[indices]
        
        # Pad if too short
        if augmented.shape[0] < max_len:
            padded = np.zeros((max_len, feature_dim), dtype=np.float32)
            padded[:augmented.shape[0]] = augmented
            augmented = padded
        elif augmented.shape[0] > max_len:
            augmented = augmented[:max_len]
            
    elif augment_type == 'noise':
        # Gaussian noise
        noise_level = random.uniform(0.01, 0.05)
        noise = np.random.normal(0, noise_level, sequence.shape)
        augmented = sequence + noise
        
    elif augment_type == 'flip':
        # Horizontal flip for hands
        # Flip x coordinates (index 0, 3, 6, ...)
        augmented = sequence.copy()
        for i in range(0, feature_dim, 3):
            augmented[:, i] = -sequence[:, i]
            
    elif augment_type == 'shift':
        # Temporal shift
        shift = random.randint(-3, 3)
        if shift != 0:
            shifted = np.zeros_like(sequence)
            if shift > 0:
                shifted[shift:] = sequence[:-shift]
            else:
                shifted[:shift] = sequence[-shift:]
            augmented = shifted
    
    return augmented.astype(np.float32)

def create_augmented_dataset(
    X: List[np.ndarray], 
    y: List[str], 
    target_multiplier: float = 2.0
) -> Tuple[List[np.ndarray], List[str]]:
    """Create augmented dataset"""
    from collections import Counter
    
    X_aug = list(X)
    y_aug = list(y)
    
    # Count samples per class
    class_counts = Counter(y)
    target_samples = int(len(X) * target_multiplier / len(class_counts))
    
    print(f"🔄 Creating augmented dataset...")
    print(f"   Original samples: {len(X)}")
    print(f"   Target per class: {target_samples}")
    
    for class_name in class_counts.keys():
        # Get indices for this class
        indices = [i for i, label in enumerate(y) if label == class_name]
        current_count = len(indices)
        
        if current_count < target_samples:
            needed = target_samples - current_count
            # Select random samples to augment
            selected = random.choices(indices, k=min(needed, len(indices) * 2))
            
            for idx in selected[:needed]:
                # Random augmentation
                aug_type = random.choice(['warp', 'noise', 'flip', 'shift'])
                augmented = augment_sequence(X[idx], aug_type)
                X_aug.append(augmented)
                y_aug.append(class_name)
    
    print(f"   Augmented samples: {len(X_aug)}")
    return X_aug, y_aug

def split_data(
    X: np.ndarray, 
    y: np.ndarray,
    test_size: float = 0.15,
    random_state: int = 42
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Split data into train and validation sets"""
    from sklearn.preprocessing import LabelEncoder
    
    # Encode labels for stratification
    encoder = LabelEncoder()
    y_encoded = encoder.fit_transform(np.argmax(y, axis=1))
    
    X_train, X_val, y_train, y_val = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=y_encoded
    )
    
    return X_train, X_val, y_train, y_val
