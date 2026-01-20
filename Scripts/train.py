"""
Training Script for FairFace CNN - MEMORY EFFICIENT VERSION
"""

import os
import sys
import time
import logging
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.callbacks import (
    ModelCheckpoint, EarlyStopping, ReduceLROnPlateau,
    TensorBoard, CSVLogger
)
from datetime import datetime
from sklearn.model_selection import train_test_split

import config
from model_architecture import create_model

# Setup logging
logging.basicConfig(
    level=getattr(logging, config.LOG_LEVEL),
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(config.LOG_FILE, encoding='utf-8'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


def setup_gpu():
    """Setup GPU configuration"""
    logger.info("=" * 60)
    logger.info("GPU SETUP")
    logger.info("=" * 60)
    
    if config.USE_GPU:
        gpus = tf.config.experimental.list_physical_devices('GPU')
        
        if gpus:
            logger.info(f"[OK] Found {len(gpus)} GPU(s)")
            for i, gpu in enumerate(gpus):
                logger.info(f"   GPU {i}: {gpu.name}")
            
            if config.GPU_MEMORY_GROWTH:
                try:
                    for gpu in gpus:
                        tf.config.experimental.set_memory_growth(gpu, True)
                    logger.info("[OK] GPU memory growth enabled")
                except RuntimeError as e:
                    logger.error(f"[ERROR] GPU setup: {e}")
            
            if config.MIXED_PRECISION:
                try:
                    from tensorflow.keras import mixed_precision
                    policy = mixed_precision.Policy('mixed_float16')
                    mixed_precision.set_global_policy(policy)
                    logger.info("[OK] Mixed precision enabled")
                except Exception as e:
                    logger.warning(f"[WARNING] Mixed precision not available: {e}")
        else:
            logger.warning("[WARNING] No GPU detected! Running on CPU")
    else:
        logger.info("Running on CPU")
    
    logger.info("=" * 60)


def load_image(image_path, base_dir):
    """
    Load and preprocess single image
    
    Args:
        image_path: Path to image
        base_dir: Base directory
        
    Returns:
        Preprocessed image tensor
    """
    # Construct full path
    full_path = tf.strings.join([base_dir, os.sep, image_path])
    
    # Read image file
    img = tf.io.read_file(full_path)
    
    # Decode image
    img = tf.image.decode_jpeg(img, channels=3)
    
    # Resize
    img = tf.image.resize(img, config.IMG_SIZE)
    
    # Normalize to [0, 1]
    img = tf.cast(img, tf.float32) / 255.0
    
    return img


def augment_image(img):
    """
    Apply data augmentation
    
    Args:
        img: Image tensor
        
    Returns:
        Augmented image
    """
    if not config.USE_AUGMENTATION:
        return img
    
    # Random flip
    if config.AUGMENTATION_PARAMS['horizontal_flip']:
        img = tf.image.random_flip_left_right(img)
    
    # Random brightness
    if 'brightness_range' in config.AUGMENTATION_PARAMS:
        brightness_delta = 0.2
        img = tf.image.random_brightness(img, brightness_delta)
    
    # Random contrast
    img = tf.image.random_contrast(img, 0.8, 1.2)
    
    # Clip values to [0, 1]
    img = tf.clip_by_value(img, 0.0, 1.0)
    
    return img


def create_dataset(df, base_dir, batch_size, is_training=True, augment=False):
    """
    Create tf.data.Dataset from DataFrame
    
    Args:
        df: DataFrame with image paths and labels
        base_dir: Base directory for images
        batch_size: Batch size
        is_training: Training mode
        augment: Apply augmentation
        
    Returns:
        tf.data.Dataset
    """
    # Extract data
    image_paths = df['file'].values
    race_labels = df['race'].map(config.RACE_TO_IDX).values
    gender_labels = df['gender'].map(config.GENDER_TO_IDX).values
    age_labels = df['age'].map(config.AGE_TO_IDX).values
    
    # Convert labels to categorical
    race_labels_cat = tf.keras.utils.to_categorical(race_labels, config.NUM_RACES)
    gender_labels_cat = tf.keras.utils.to_categorical(gender_labels, config.NUM_GENDERS)
    age_labels_cat = tf.keras.utils.to_categorical(age_labels, config.NUM_AGE_GROUPS)
    
    # Create dataset
    dataset = tf.data.Dataset.from_tensor_slices((
        image_paths,
        {
            'race_output': race_labels_cat,
            'gender_output': gender_labels_cat,
            'age_output': age_labels_cat
        }
    ))
    
    # Load images
    def load_and_preprocess(path, labels):
        img = load_image(path, base_dir)
        if augment and is_training:
            img = augment_image(img)
        return img, labels
    
    dataset = dataset.map(
        load_and_preprocess,
        num_parallel_calls=tf.data.AUTOTUNE
    )
    
    # Shuffle and batch
    if is_training:
        dataset = dataset.shuffle(buffer_size=1000, seed=config.RANDOM_SEED)
    
    dataset = dataset.batch(batch_size)
    dataset = dataset.prefetch(tf.data.AUTOTUNE)
    
    return dataset


def prepare_datasets(csv_path, base_dir):
    """
    Prepare train, validation, and test datasets
    
    Args:
        csv_path: Path to CSV file
        base_dir: Base directory
        
    Returns:
        train_dataset, val_dataset, test_dataset, steps_per_epoch, validation_steps
    """
    logger.info("=" * 60)
    logger.info("PREPARING DATASETS")
    logger.info("=" * 60)
    
    # Load CSV
    logger.info(f"Loading CSV: {csv_path}")
    df = pd.read_csv(csv_path)
    logger.info(f"[OK] Loaded {len(df):,} samples")
    
    # Check label format and convert if needed
    if df['race'].dtype != 'object':
        logger.info("Converting integer labels to strings...")
        df = config.convert_labels_to_string(df)
        logger.info("[OK] Labels converted")
    
    # Split data
    logger.info("\n[INFO] Splitting data...")
    
    # Create stratification column
    df['stratify_col'] = df['race'].astype(str) + '_' + df['gender'].astype(str)
    
    # Train/Test split
    train_df, test_df = train_test_split(
        df,
        test_size=config.TEST_SPLIT,
        random_state=config.RANDOM_SEED,
        stratify=df['stratify_col']
    )
    
    # Train/Val split
    val_size = config.VALIDATION_SPLIT / (1 - config.TEST_SPLIT)
    train_df, val_df = train_test_split(
        train_df,
        test_size=val_size,
        random_state=config.RANDOM_SEED,
        stratify=train_df['stratify_col']
    )
    
    logger.info(f"[OK] Train set: {len(train_df):,} samples")
    logger.info(f"[OK] Val set: {len(val_df):,} samples")
    logger.info(f"[OK] Test set: {len(test_df):,} samples")
    
    # Create datasets
    logger.info("\n[INFO] Creating tf.data pipelines...")
    
    train_dataset = create_dataset(
        train_df, base_dir, config.BATCH_SIZE,
        is_training=True, augment=config.USE_AUGMENTATION
    )
    
    val_dataset = create_dataset(
        val_df, base_dir, config.VALIDATION_BATCH_SIZE,
        is_training=False, augment=False
    )
    
    test_dataset = create_dataset(
        test_df, base_dir, config.VALIDATION_BATCH_SIZE,
        is_training=False, augment=False
    )
    
    # Calculate steps
    steps_per_epoch = len(train_df) // config.BATCH_SIZE
    validation_steps = len(val_df) // config.VALIDATION_BATCH_SIZE
    test_steps = len(test_df) // config.VALIDATION_BATCH_SIZE
    
    logger.info(f"[OK] Steps per epoch: {steps_per_epoch}")
    logger.info(f"[OK] Validation steps: {validation_steps}")
    logger.info(f"[OK] Test steps: {test_steps}")
    
    logger.info("=" * 60)
    
    return train_dataset, val_dataset, test_dataset, steps_per_epoch, validation_steps


def create_callbacks(model_name=None):
    """Create training callbacks"""
    model_name = model_name or config.MODEL_NAME
    callbacks = []
    
    logger.info("=" * 60)
    logger.info("CREATING CALLBACKS")
    logger.info("=" * 60)
    
    # Model checkpoint
    checkpoint_path = config.get_checkpoint_path(model_name)
    checkpoint = ModelCheckpoint(
        filepath=checkpoint_path,
        monitor=config.CHECKPOINT_MONITOR,
        save_best_only=config.SAVE_BEST_ONLY,
        save_weights_only=config.SAVE_WEIGHTS_ONLY,
        mode=config.CHECKPOINT_MODE,
        verbose=1
    )
    callbacks.append(checkpoint)
    logger.info(f"[OK] ModelCheckpoint: {checkpoint_path}")
    
    # Early stopping
    if config.EARLY_STOPPING:
        early_stop = EarlyStopping(
            monitor=config.CHECKPOINT_MONITOR,
            patience=config.EARLY_STOPPING_PATIENCE,
            min_delta=config.EARLY_STOPPING_MIN_DELTA,
            mode=config.CHECKPOINT_MODE,
            verbose=1,
            restore_best_weights=True
        )
        callbacks.append(early_stop)
        logger.info(f"[OK] EarlyStopping: patience={config.EARLY_STOPPING_PATIENCE}")
    
    # Learning rate reduction
    if config.LR_SCHEDULE == 'reduce_on_plateau':
        reduce_lr = ReduceLROnPlateau(
            monitor=config.CHECKPOINT_MONITOR,
            factor=config.LR_FACTOR,
            patience=config.LR_PATIENCE,
            min_lr=config.MIN_LEARNING_RATE,
            mode=config.CHECKPOINT_MODE,
            verbose=1
        )
        callbacks.append(reduce_lr)
        logger.info(f"[OK] ReduceLROnPlateau")
    
    # TensorBoard
    tensorboard_dir = os.path.join(
        config.LOGS_DIR,
        f"tensorboard_{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    )
    tensorboard = TensorBoard(
        log_dir=tensorboard_dir,
        histogram_freq=1,
        write_graph=True,
        update_freq=config.TENSORBOARD_UPDATE_FREQ
    )
    callbacks.append(tensorboard)
    logger.info(f"[OK] TensorBoard: {tensorboard_dir}")
    
    # CSV Logger
    csv_log_path = os.path.join(
        config.LOGS_DIR,
        f"training_log_{datetime.now().strftime('%Y%m%d-%H%M%S')}.csv"
    )
    csv_logger = CSVLogger(csv_log_path, append=True)
    callbacks.append(csv_logger)
    logger.info(f"[OK] CSVLogger: {csv_log_path}")
    
    logger.info("=" * 60)
    
    return callbacks


def main():
    """Main training pipeline"""
    logger.info("=" * 70)
    logger.info("FAIRFACE CNN TRAINING - MEMORY EFFICIENT VERSION")
    logger.info("=" * 70)
    logger.info(f"TensorFlow version: {tf.__version__}")
    logger.info(f"Python version: {sys.version}")
    logger.info("=" * 70)
    
    # Print configuration
    config.print_config()
    
    # Setup GPU
    setup_gpu()
    
    # Check GPU
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        logger.info(f"\n[OK] GPUs available: {len(gpus)}")
    else:
        logger.warning("\n[WARNING] No GPU detected")
    
    try:
        # Check balanced dataset
        csv_path = config.BALANCED_CSV
        if not os.path.exists(csv_path):
            logger.warning("\n" + "=" * 70)
            logger.warning("[WARNING] BALANCED DATASET NOT FOUND!")
            logger.warning("=" * 70)
            logger.warning(f"File: {csv_path}")
            logger.warning("\nPlease run: python newbalance.py")
            logger.warning("=" * 70)
            
            response = input("\nContinue with unbalanced data? (yes/no): ")
            if response.lower() != 'yes':
                logger.info("Training cancelled")
                return
            
            csv_path = config.TRAIN_LABELS_CSV
        else:
            logger.info("\n[OK] Using balanced dataset")
        
        # Prepare datasets
        train_dataset, val_dataset, test_dataset, steps_per_epoch, validation_steps = prepare_datasets(
            csv_path, config.BASE_DIR
        )
        
        # Create model
        logger.info("\n" + "=" * 70)
        logger.info("CREATING MODEL")
        logger.info("=" * 70)
        
        model, model_builder = create_model()
        
        # Create callbacks
        callbacks = create_callbacks()
        
        # Train model
        logger.info("\n" + "=" * 70)
        logger.info("STARTING TRAINING")
        logger.info("=" * 70)
        logger.info(f"Epochs: {config.EPOCHS}")
        logger.info(f"Batch size: {config.BATCH_SIZE}")
        logger.info(f"Steps per epoch: {steps_per_epoch}")
        logger.info("=" * 70)
        
        start_time = time.time()
        
        history = model.fit(
            train_dataset,
            validation_data=val_dataset,
            epochs=config.EPOCHS,
            callbacks=callbacks,
            verbose=config.VERBOSE
        )
        
        training_time = time.time() - start_time
        
        logger.info("\n" + "=" * 70)
        logger.info("[OK] TRAINING COMPLETE")
        logger.info("=" * 70)
        logger.info(f"Total time: {training_time/3600:.2f} hours")
        logger.info(f"Avg per epoch: {training_time/len(history.history['loss'])/60:.2f} min")
        logger.info("=" * 70)
        
        # Save final model
        logger.info("\n[INFO] Saving final model...")
        final_path = config.get_model_path()
        model.save(final_path)
        logger.info(f"[OK] Model saved: {final_path}")
        
        # Save as SavedModel
        savedmodel_path = final_path.replace('.h5', '_savedmodel')
        model.save(savedmodel_path, save_format='tf')
        logger.info(f"[OK] SavedModel: {savedmodel_path}")
        
        # Print best metrics
        best_metrics = {
            'best_val_loss': min(history.history['val_loss']),
            'best_val_race_acc': max(history.history['val_race_output_accuracy']),
            'best_val_gender_acc': max(history.history['val_gender_output_accuracy']),
            'best_val_age_acc': max(history.history['val_age_output_accuracy'])
        }
        
        logger.info("\n[STATS] Best Validation Metrics:")
        logger.info(f"  Loss: {best_metrics['best_val_loss']:.4f}")
        logger.info(f"  Race Acc: {best_metrics['best_val_race_acc']*100:.2f}%")
        logger.info(f"  Gender Acc: {best_metrics['best_val_gender_acc']*100:.2f}%")
        logger.info(f"  Age Acc: {best_metrics['best_val_age_acc']*100:.2f}%")
        
        logger.info("\n" + "=" * 70)
        logger.info("[OK] TRAINING PIPELINE COMPLETE!")
        logger.info("=" * 70)
        logger.info("\n[NEXT STEPS]:")
        logger.info("  1. python evaluate.py")
        logger.info("  2. python inference.py")
        logger.info("=" * 70)
        
        return model, history
        
    except Exception as e:
        logger.error(f"\n[ERROR] Training failed: {e}")
        import traceback
        traceback.print_exc()
        raise


if __name__ == "__main__":
    try:
        model, history = main()
    except KeyboardInterrupt:
        logger.warning("\n\n[WARNING] Training interrupted by user")
        sys.exit(1)
    except Exception:
        sys.exit(1)