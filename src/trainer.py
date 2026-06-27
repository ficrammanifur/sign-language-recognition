import time
import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras import callbacks
from tensorflow.keras.utils import to_categorical
from sklearn.utils.class_weight import compute_class_weight
import os

def train_model(
    model,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    config: dict
) -> tuple:
    """
    Train the model with callbacks
    
    Returns:
        history: Training history
        training_time: Training time in seconds
    """
    # Callbacks
    callbacks_list = [
        callbacks.EarlyStopping(
            monitor='val_accuracy',
            patience=config.get('patience', 20),
            restore_best_weights=True,
            verbose=1,
            mode='max'
        ),
        callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=8,
            min_lr=1e-6,
            verbose=1
        ),
        callbacks.ModelCheckpoint(
            os.path.join(config.get('model_dir', 'models'), 'best_model.h5'),
            monitor='val_accuracy',
            save_best_only=True,
            verbose=1,
            mode='max'
        ),
        callbacks.CSVLogger('training_log.csv')
    ]
    
    # Class weights
    y_train_encoded = np.argmax(y_train, axis=1)
    class_weights = compute_class_weight(
        'balanced',
        classes=np.unique(y_train_encoded),
        y=y_train_encoded
    )
    class_weight_dict = dict(enumerate(class_weights))
    
    # Training
    print(f"\n🚀 Training started...")
    print(f"   Train samples: {X_train.shape[0]}")
    print(f"   Validation samples: {X_val.shape[0]}")
    print(f"   Classes: {y_train.shape[1]}")
    print(f"   Batch size: {config.get('batch_size', 32)}")
    print(f"   Epochs: {config.get('epochs', 150)}")
    
    start_time = time.time()
    
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=config.get('epochs', 150),
        batch_size=config.get('batch_size', 32),
        callbacks=callbacks_list,
        class_weight=class_weight_dict,
        verbose=1
    )
    
    training_time = time.time() - start_time
    print(f"\n✅ Training completed in {training_time/60:.2f} minutes!")
    
    return history, training_time

def plot_training_history(history, save_path: str = None):
    """Plot training history"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    
    # Accuracy
    ax1.plot(history.history['accuracy'], label='Train Accuracy', linewidth=2)
    ax1.plot(history.history['val_accuracy'], label='Validation Accuracy', linewidth=2)
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Accuracy', fontsize=12)
    ax1.set_title(f'Model Accuracy (Best: {max(history.history["val_accuracy"]):.2%})',
                  fontsize=14, fontweight='bold')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Best accuracy
    best_acc = max(history.history['val_accuracy'])
    best_epoch = history.history['val_accuracy'].index(best_acc)
    ax1.scatter(best_epoch, best_acc, color='red', s=100, zorder=5)
    ax1.annotate(f'Best: {best_acc:.2%}',
                 xy=(best_epoch, best_acc),
                 xytext=(best_epoch+5, best_acc-0.05),
                 fontsize=10, fontweight='bold',
                 arrowprops=dict(arrowstyle='->', color='red'))
    
    # Loss
    ax2.plot(history.history['loss'], label='Train Loss', linewidth=2)
    ax2.plot(history.history['val_loss'], label='Validation Loss', linewidth=2)
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Loss', fontsize=12)
    ax2.set_title(f'Model Loss (Best: {min(history.history["val_loss"]):.4f})',
                  fontsize=14, fontweight='bold')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Best loss
    best_loss = min(history.history['val_loss'])
    best_loss_epoch = history.history['val_loss'].index(best_loss)
    ax2.scatter(best_loss_epoch, best_loss, color='green', s=100, zorder=5)
    ax2.annotate(f'Best: {best_loss:.4f}',
                 xy=(best_loss_epoch, best_loss),
                 xytext=(best_loss_epoch+5, best_loss+0.3),
                 fontsize=10, fontweight='bold',
                 arrowprops=dict(arrowstyle='->', color='green'))
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✅ Plot saved: {save_path}")
    
    plt.show()
    return fig

def evaluate_model(
    model,
    X_val: np.ndarray,
    y_val: np.ndarray,
    class_names: list
) -> dict:
    """Evaluate model and return metrics"""
    # Evaluate
    val_loss, val_accuracy = model.evaluate(X_val, y_val, verbose=0)
    
    # Predict
    y_pred_probs = model.predict(X_val, verbose=0)
    y_pred = np.argmax(y_pred_probs, axis=1)
    y_true = np.argmax(y_val, axis=1)
    
    # Per class accuracy
    class_accuracies = {}
    for i, class_name in enumerate(class_names):
        mask = (y_true == i)
        if np.sum(mask) > 0:
            acc = np.mean(y_pred[mask] == i)
            class_accuracies[class_name] = acc
    
    # Classification report
    report = classification_report(
        y_true, y_pred,
        target_names=class_names,
        digits=4,
        output_dict=True
    )
    
    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    
    metrics = {
        'val_loss': float(val_loss),
        'val_accuracy': float(val_accuracy),
        'class_accuracies': class_accuracies,
        'classification_report': report,
        'confusion_matrix': cm.tolist(),
        'mean_class_accuracy': np.mean(list(class_accuracies.values()))
    }
    
    print(f"\n📊 Evaluation Results:")
    print(f"   Validation Accuracy: {val_accuracy:.2%}")
    print(f"   Mean Class Accuracy: {metrics['mean_class_accuracy']:.2%}")
    
    return metrics

def save_training_results(
    history,
    metrics: dict,
    save_dir: str,
    model,
    X_val: np.ndarray,
    y_val: np.ndarray,
    class_names: list
):
    """Save all training results"""
    os.makedirs(save_dir, exist_ok=True)
    
    # Save history
    with open(os.path.join(save_dir, 'history.json'), 'w') as f:
        json.dump(history.history, f)
    
    # Save metrics
    with open(os.path.join(save_dir, 'metrics.json'), 'w') as f:
        json.dump(metrics, f, indent=2)
    
    # Save classification report as text
    report = classification_report(
        np.argmax(model.predict(X_val, verbose=0), axis=1),
        np.argmax(y_val, axis=1),
        target_names=class_names,
        digits=4
    )
    with open(os.path.join(save_dir, 'classification_report.txt'), 'w') as f:
        f.write("CLASSIFICATION REPORT\n")
        f.write("="*60 + "\n\n")
        f.write(report)
    
    # Plot confusion matrix
    cm = np.array(metrics['confusion_matrix'])
    plt.figure(figsize=(16, 14))
    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues',
        xticklabels=class_names,
        yticklabels=class_names,
        annot_kws={'size': 8}
    )
    plt.title(f'Confusion Matrix (Acc: {metrics["val_accuracy"]:.2%})',
              fontsize=16, fontweight='bold')
    plt.xlabel('Predicted', fontsize=14)
    plt.ylabel('True', fontsize=14)
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'confusion_matrix.png'), dpi=300)
    plt.close()
    
    # Plot training history
    plot_training_history(
        history,
        save_path=os.path.join(save_dir, 'training_history.png')
    )
    
    print(f"✅ All results saved to: {save_dir}")
