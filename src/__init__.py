"""
Sign Language Recognition Package
Real-time Sign Language Recognition using MediaPipe and LSTM
"""

__version__ = "1.0.0"
__author__ = "Your Name"

from src.data_loader import load_dataset, get_class_names, get_dataset_stats
from src.preprocessor import (
    pad_sequences, normalize_features, augment_sequence,
    create_augmented_dataset, split_data
)
from src.model_builder import (
    build_lstm_model, build_attention_model,
    get_model_summary, save_model
)
from src.trainer import (
    train_model, plot_training_history,
    evaluate_model, save_training_results
)
from src.predictor import SignLanguagePredictor
from src.utils import (
    setup_logging, load_config, save_config,
    get_timestamp, ensure_dir
)

__all__ = [
    'load_dataset', 'get_class_names', 'get_dataset_stats',
    'pad_sequences', 'normalize_features', 'augment_sequence',
    'create_augmented_dataset', 'split_data',
    'build_lstm_model', 'build_attention_model',
    'get_model_summary', 'save_model',
    'train_model', 'plot_training_history',
    'evaluate_model', 'save_training_results',
    'SignLanguagePredictor',
    'setup_logging', 'load_config', 'save_config',
    'get_timestamp', 'ensure_dir'
]
