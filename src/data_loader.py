import os
import glob
import numpy as np
from tqdm import tqdm
from typing import Tuple, List, Dict, Optional

def load_dataset(data_path: str) -> Tuple[List[np.ndarray], List[str], List[str]]:
    """
    Load all .npy files from dataset
    
    Args:
        data_path: Path to dataset folder
        
    Returns:
        X: List of sequences
        y: List of labels
        class_names: List of unique class names
    """
    X = []
    y = []
    
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Dataset path not found: {data_path}")
    
    # Get all class folders
    word_folders = [f for f in os.listdir(data_path) 
                    if os.path.isdir(os.path.join(data_path, f))]
    
    print(f"📚 Total classes found: {len(word_folders)}")
    
    # Count total files
    total_files = 0
    for word in word_folders:
        folder_path = os.path.join(data_path, word)
        npy_files = glob.glob(f'{folder_path}/*.npy')
        total_files += len(npy_files)
    
    print(f"📊 Total .npy files: {total_files}")
    print("\n⏳ Loading data...")
    
    pbar = tqdm(total=total_files, desc="Loading files", unit="file")
    
    for word in word_folders:
        folder_path = os.path.join(data_path, word)
        npy_files = glob.glob(f'{folder_path}/*.npy')
        
        for file in npy_files:
            try:
                sequence = np.load(file)
                # Validate shape
                if len(sequence.shape) == 2:
                    X.append(sequence)
                    y.append(word)
            except Exception as e:
                print(f"⚠️ Error loading {file}: {e}")
            pbar.update(1)
    
    pbar.close()
    
    class_names = sorted(list(set(y)))
    
    print(f"\n✅ Loaded {len(X)} samples from {len(class_names)} classes")
    return X, y, class_names

def get_class_names(data_path: str) -> List[str]:
    """Get list of class names from dataset"""
    if not os.path.exists(data_path):
        return []
    
    folders = [f for f in os.listdir(data_path) 
               if os.path.isdir(os.path.join(data_path, f))]
    return sorted(folders)

def get_dataset_stats(data_path: str) -> Dict:
    """Get dataset statistics"""
    stats = {}
    
    if not os.path.exists(data_path):
        return stats
    
    folders = [f for f in os.listdir(data_path) 
               if os.path.isdir(os.path.join(data_path, f))]
    
    total_samples = 0
    class_stats = {}
    
    for folder in folders:
        folder_path = os.path.join(data_path, folder)
        files = glob.glob(f'{folder_path}/*.npy')
        n_samples = len(files)
        total_samples += n_samples
        
        # Analyze frame counts
        frame_counts = []
        for file in files:
            try:
                seq = np.load(file)
                if len(seq.shape) == 2:
                    frame_counts.append(seq.shape[0])
            except:
                continue
        
        class_stats[folder] = {
            'samples': n_samples,
            'min_frames': min(frame_counts) if frame_counts else 0,
            'max_frames': max(frame_counts) if frame_counts else 0,
            'avg_frames': np.mean(frame_counts) if frame_counts else 0
        }
    
    stats['total_classes'] = len(folders)
    stats['total_samples'] = total_samples
    stats['class_stats'] = class_stats
    stats['avg_samples_per_class'] = total_samples / len(folders) if folders else 0
    
    return stats
