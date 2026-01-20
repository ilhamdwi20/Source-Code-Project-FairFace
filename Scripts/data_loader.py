"""
Data Loader Module for FairFace Dataset - MEMORY EFFICIENT VERSION with VISUALIZATION
Uses tf.data pipeline instead of loading all images to RAM
Synchronized with train.py methodology
"""

import os
import pandas as pd
import numpy as np
import tensorflow as tf
import logging
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import seaborn as sns
import cv2
from datetime import datetime

import config

# Setup logging
logging.basicConfig(
    level=getattr(logging, config.LOG_LEVEL),
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(config.LOG_FILE, encoding='utf-8'),
        logging.StreamHandler()
    ]
)

import sys
for handler in logging.root.handlers:
    if isinstance(handler, logging.StreamHandler) and handler.stream == sys.stderr:
        handler.stream = open(sys.stderr.fileno(), mode='w', encoding='utf-8', buffering=1)
        
logger = logging.getLogger(__name__)


def load_image(image_path, base_dir):
    """
    Load and preprocess single image using TensorFlow
    Memory-efficient - image not kept in RAM
    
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
    if config.AUGMENTATION_PARAMS.get('horizontal_flip', False):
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
    Create MEMORY-EFFICIENT tf.data.Dataset from DataFrame
    Images loaded on-the-fly, not stored in RAM
    
    Args:
        df: DataFrame with image paths and labels
        base_dir: Base directory for images
        batch_size: Batch size
        is_training: Training mode
        augment: Apply augmentation
        
    Returns:
        tf.data.Dataset
    """
    logger.info(f"Creating dataset from {len(df):,} samples...")
    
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
    
    # Load images on-the-fly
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
    
    logger.info(f"✅ Dataset created (batches of {batch_size})")
    
    return dataset


class FairFaceDataLoader:
    """
    MEMORY-EFFICIENT Data Loader for FairFace with VISUALIZATION
    Uses tf.data pipeline - NO RAM overflow!
    """
    
    def __init__(self, csv_path=None, base_dir=None, use_balanced=True):
        """
        Initialize data loader
        
        Args:
            csv_path: Path to CSV file (None = auto-detect)
            base_dir: Base directory containing images
            use_balanced: Use balanced dataset (RECOMMENDED)
        """
        self.base_dir = base_dir or config.BASE_DIR
        self.use_balanced = use_balanced
        
        # Auto-detect CSV path
        if csv_path is None:
            if use_balanced:
                if os.path.exists(config.BALANCED_CSV):
                    self.csv_path = config.BALANCED_CSV
                    logger.info("✓ Using BALANCED dataset")
                else:
                    logger.warning("⚠️ Balanced CSV not found!")
                    logger.warning(f"   Expected: {config.BALANCED_CSV}")
                    logger.warning("   Please run: python newbalance.py")
                    logger.warning("   Falling back to unbalanced data...")
                    self.csv_path = config.TRAIN_LABELS_CSV
                    self.use_balanced = False
            else:
                self.csv_path = config.TRAIN_LABELS_CSV
                logger.info("Using UNBALANCED dataset")
        else:
            self.csv_path = csv_path
        
        logger.info("=" * 60)
        logger.info("FAIRFACE DATA LOADER")
        logger.info("=" * 60)
        logger.info(f"CSV: {self.csv_path}")
        logger.info(f"Base Dir: {self.base_dir}")
        logger.info(f"Using Balanced: {self.use_balanced}")
        
        if not os.path.exists(self.csv_path):
            raise FileNotFoundError(f"CSV not found: {self.csv_path}")
        
        # Data containers (DataFrames only - NOT images!)
        self.df = None
        self.train_df = None
        self.val_df = None
        self.test_df = None
        
    def load_dataframe(self):
        """Load and validate dataframe"""
        logger.info("=" * 60)
        logger.info("LOADING DATAFRAME")
        logger.info("=" * 60)
        
        try:
            self.df = pd.read_csv(self.csv_path)
            logger.info(f"✅ Loaded {len(self.df):,} samples")
        except Exception as e:
            logger.error(f"❌ Error: {e}")
            raise
        
        # Verify columns
        required_cols = ['file', 'race', 'gender', 'age']
        missing = [c for c in required_cols if c not in self.df.columns]
        
        if missing:
            raise ValueError(f"Missing columns: {missing}")
        
        logger.info("✅ All required columns present")
        
        # Convert labels if needed
        if self.df['race'].dtype != 'object':
            logger.info("Converting labels to strings...")
            self.df = config.convert_labels_to_string(self.df)
            logger.info("✅ Labels converted")
        
        # Validate labels
        self._validate_labels()
        
        # Show distribution
        self._show_distribution()
        
        # Check balance quality
        if self.use_balanced:
            self._check_balance()
        
        return self.df
    
    def _validate_labels(self):
        """Validate all labels"""
        logger.info("\n🔍 Validating labels...")
        
        invalid_race = set(self.df['race'].unique()) - set(config.RACE_TO_IDX.keys())
        if invalid_race:
            raise ValueError(f"Invalid race labels: {invalid_race}")
        
        invalid_gender = set(self.df['gender'].unique()) - set(config.GENDER_TO_IDX.keys())
        if invalid_gender:
            raise ValueError(f"Invalid gender labels: {invalid_gender}")
        
        invalid_age = set(self.df['age'].unique()) - set(config.AGE_TO_IDX.keys())
        if invalid_age:
            raise ValueError(f"Invalid age labels: {invalid_age}")
        
        logger.info("✅ All labels valid")
    
    def _show_distribution(self):
        """Show data distribution"""
        logger.info("\n📊 Dataset Distribution:")
        
        logger.info(f"\nRace:")
        for race, count in self.df['race'].value_counts().sort_index().items():
            pct = (count / len(self.df)) * 100
            logger.info(f"  {race:20s}: {count:6,} ({pct:5.2f}%)")
        
        logger.info(f"\nGender:")
        for gender, count in self.df['gender'].value_counts().items():
            pct = (count / len(self.df)) * 100
            logger.info(f"  {gender:20s}: {count:6,} ({pct:5.2f}%)")
        
        logger.info(f"\nAge (top 5):")
        for age, count in list(self.df['age'].value_counts().items())[:5]:
            pct = (count / len(self.df)) * 100
            logger.info(f"  {age:20s}: {count:6,} ({pct:5.2f}%)")
    
    def _check_balance(self):
        """Check balance quality"""
        logger.info("\n⚖️ Balance Quality:")
        
        counts = self.df.groupby(['race', 'gender', 'age']).size()
        
        if len(counts) > 0 and counts.min() > 0:
            min_c, max_c, med_c = counts.min(), counts.max(), counts.median()
            ratio = max_c / min_c
            
            logger.info(f"  Min: {min_c} | Max: {max_c} | Median: {int(med_c)}")
            logger.info(f"  Imbalance ratio: {ratio:.2f}:1")
            
            if ratio <= 2:
                logger.info("  ✅ Excellent!")
            elif ratio <= 3:
                logger.info("  ✅ Good")
            elif ratio <= 5:
                logger.info("  ⚠️ Acceptable")
            else:
                logger.warning("  ⚠️ Poor balance")
    
    def split_data(self, test_size=None, val_size=None, random_state=None):
        """
        Split data into train/val/test DataFrames (NOT images!)
        
        Args:
            test_size: Test proportion
            val_size: Validation proportion
            random_state: Random seed
        """
        if self.df is None:
            self.load_dataframe()
        
        test_size = test_size or config.TEST_SPLIT
        val_size = val_size or config.VALIDATION_SPLIT
        random_state = random_state or config.RANDOM_SEED
        
        logger.info("=" * 60)
        logger.info("SPLITTING DATA")
        logger.info("=" * 60)
        logger.info(f"Train: {(1-test_size-val_size)*100:.0f}%")
        logger.info(f"Val: {val_size*100:.0f}%")
        logger.info(f"Test: {test_size*100:.0f}%")
        logger.info(f"Random seed: {random_state}")
        
        # Create stratification column
        self.df['stratify_col'] = (
            self.df['race'].astype(str) + '_' + 
            self.df['gender'].astype(str)
        )
        
        # Split: Train+Val vs Test
        try:
            train_val_df, self.test_df = train_test_split(
                self.df,
                test_size=test_size,
                random_state=random_state,
                stratify=self.df['stratify_col']
            )
            logger.info("✅ Stratified split (race+gender)")
        except Exception as e:
            logger.warning(f"Stratification failed: {e}")
            train_val_df, self.test_df = train_test_split(
                self.df,
                test_size=test_size,
                random_state=random_state
            )
            logger.info("⚠️ Split without stratification")
        
        # Split: Train vs Val
        val_ratio = val_size / (1 - test_size)
        try:
            self.train_df, self.val_df = train_test_split(
                train_val_df,
                test_size=val_ratio,
                random_state=random_state,
                stratify=train_val_df['stratify_col']
            )
        except:
            self.train_df, self.val_df = train_test_split(
                train_val_df,
                test_size=val_ratio,
                random_state=random_state
            )
        
        # Clean up
        self.df.drop('stratify_col', axis=1, inplace=True, errors='ignore')
        self.train_df.drop('stratify_col', axis=1, inplace=True, errors='ignore')
        self.val_df.drop('stratify_col', axis=1, inplace=True, errors='ignore')
        self.test_df.drop('stratify_col', axis=1, inplace=True, errors='ignore')
        
        logger.info(f"✅ Train: {len(self.train_df):,} samples")
        logger.info(f"✅ Val: {len(self.val_df):,} samples")
        logger.info(f"✅ Test: {len(self.test_df):,} samples")
        
        return self.train_df, self.val_df, self.test_df
    
    def create_tf_datasets(self, batch_size=None, augment_train=True):
        """
        Create tf.data.Dataset objects (MEMORY EFFICIENT!)
        
        Args:
            batch_size: Batch size
            augment_train: Apply augmentation to training data
            
        Returns:
            train_dataset, val_dataset, test_dataset
        """
        if self.train_df is None:
            self.split_data()
        
        batch_size = batch_size or config.BATCH_SIZE
        
        logger.info("=" * 60)
        logger.info("CREATING TF.DATA PIPELINES")
        logger.info("=" * 60)
        logger.info(f"Batch size: {batch_size}")
        logger.info(f"Augmentation: {augment_train and config.USE_AUGMENTATION}")
        
        # Create datasets
        train_dataset = create_dataset(
            self.train_df, 
            self.base_dir, 
            batch_size,
            is_training=True,
            augment=augment_train and config.USE_AUGMENTATION
        )
        
        val_dataset = create_dataset(
            self.val_df,
            self.base_dir,
            config.VALIDATION_BATCH_SIZE,
            is_training=False,
            augment=False
        )
        
        test_dataset = create_dataset(
            self.test_df,
            self.base_dir,
            config.VALIDATION_BATCH_SIZE,
            is_training=False,
            augment=False
        )
        
        # Calculate steps
        steps_per_epoch = len(self.train_df) // batch_size
        validation_steps = len(self.val_df) // config.VALIDATION_BATCH_SIZE
        test_steps = len(self.test_df) // config.VALIDATION_BATCH_SIZE
        
        logger.info(f"\n📊 Steps per epoch: {steps_per_epoch}")
        logger.info(f"📊 Validation steps: {validation_steps}")
        logger.info(f"📊 Test steps: {test_steps}")
        
        logger.info("=" * 60)
        
        return train_dataset, val_dataset, test_dataset, steps_per_epoch, validation_steps
    
    def visualize_sample_images(self, num_samples=12, save_path=None):
        """
        Visualize random sample images from dataset
        
        Args:
            num_samples: Number of samples to show (default: 12)
            save_path: Path to save visualization (optional)
        """
        logger.info("\n" + "=" * 60)
        logger.info("📸 VISUALIZING SAMPLE IMAGES")
        logger.info("=" * 60)
        
        if self.df is None:
            self.load_dataframe()
        
        # Sample random images
        samples = self.df.sample(n=min(num_samples, len(self.df)), random_state=42)
        
        # Calculate grid size
        cols = 4
        rows = (num_samples + cols - 1) // cols
        
        fig, axes = plt.subplots(rows, cols, figsize=(16, rows * 4))
        axes = axes.flatten() if num_samples > 1 else [axes]
        
        for idx, (_, row) in enumerate(samples.iterrows()):
            if idx >= num_samples:
                break
            
            # Load image
            img_path = os.path.join(self.base_dir, row['file'])
            try:
                img = cv2.imread(img_path)
                if img is None:
                    img_array = np.fromfile(img_path, dtype=np.uint8)
                    img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
                
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                
                # Display
                axes[idx].imshow(img)
                axes[idx].axis('off')
                
                # Title with labels
                title = f"{row['race']}\n{row['gender']}, {row['age']}"
                axes[idx].set_title(title, fontsize=10, fontweight='bold')
                
            except Exception as e:
                axes[idx].text(0.5, 0.5, f"Error loading\n{row['file']}", 
                              ha='center', va='center', fontsize=8)
                axes[idx].axis('off')
        
        # Hide empty subplots
        for idx in range(num_samples, len(axes)):
            axes[idx].axis('off')
        
        plt.suptitle('Sample Images from Dataset', fontsize=16, fontweight='bold', y=0.995)
        plt.tight_layout()
        
        # Save
        if save_path is None:
            viz_dir = os.path.join(os.path.dirname(self.csv_path), 'visualizations')
            os.makedirs(viz_dir, exist_ok=True)
            save_path = os.path.join(viz_dir, 'sample_images.png')
        
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"✅ Saved: {save_path}")
        plt.close()
        
        return save_path
    
    def visualize_augmentation(self, num_examples=3, augmentations_per_image=4, save_path=None):
        """
        Visualize data augmentation effects
        
        Args:
            num_examples: Number of original images to show
            augmentations_per_image: Number of augmented versions per image
            save_path: Path to save visualization
        """
        logger.info("\n" + "=" * 60)
        logger.info("🎨 VISUALIZING DATA AUGMENTATION")
        logger.info("=" * 60)
        
        if not config.USE_AUGMENTATION:
            logger.warning("⚠️ Augmentation is disabled in config!")
            return None
        
        if self.df is None:
            self.load_dataframe()
        
        # Sample images
        samples = self.df.sample(n=num_examples, random_state=42)
        
        fig, axes = plt.subplots(num_examples, augmentations_per_image + 1, 
                                figsize=(20, num_examples * 4))
        
        if num_examples == 1:
            axes = axes.reshape(1, -1)
        
        for row_idx, (_, sample) in enumerate(samples.iterrows()):
            img_path = os.path.join(self.base_dir, sample['file'])
            
            try:
                # Load original
                img = cv2.imread(img_path)
                if img is None:
                    img_array = np.fromfile(img_path, dtype=np.uint8)
                    img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
                
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                img_resized = cv2.resize(img, config.IMG_SIZE)
                img_norm = img_resized.astype(np.float32) / 255.0
                
                # Show original
                axes[row_idx, 0].imshow(img_resized)
                axes[row_idx, 0].set_title('ORIGINAL', fontweight='bold', fontsize=11)
                axes[row_idx, 0].axis('off')
                
                # Apply augmentations
                img_tensor = tf.constant(img_norm)
                
                for aug_idx in range(augmentations_per_image):
                    aug_img = augment_image(img_tensor).numpy()
                    aug_img = np.clip(aug_img, 0, 1)
                    
                    axes[row_idx, aug_idx + 1].imshow(aug_img)
                    axes[row_idx, aug_idx + 1].set_title(f'Augmented #{aug_idx+1}', 
                                                         fontsize=10)
                    axes[row_idx, aug_idx + 1].axis('off')
                
                # Add label info on left
                label_text = f"{sample['race']}\n{sample['gender']}\n{sample['age']}"
                fig.text(0.02, 1 - (row_idx + 0.5) / num_examples, label_text,
                        fontsize=9, ha='left', va='center',
                        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
                
            except Exception as e:
                logger.error(f"Error processing {sample['file']}: {e}")
                for col_idx in range(augmentations_per_image + 1):
                    axes[row_idx, col_idx].text(0.5, 0.5, 'Error', 
                                               ha='center', va='center')
                    axes[row_idx, col_idx].axis('off')
        
        plt.suptitle('Data Augmentation Examples', fontsize=16, fontweight='bold')
        plt.tight_layout(rect=[0.03, 0, 1, 0.98])
        
        # Save
        if save_path is None:
            viz_dir = os.path.join(os.path.dirname(self.csv_path), 'visualizations')
            os.makedirs(viz_dir, exist_ok=True)
            save_path = os.path.join(viz_dir, 'augmentation_examples.png')
        
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"✅ Saved: {save_path}")
        plt.close()
        
        return save_path
    
    def create_all_visualizations(self):
        """
        Create all visualizations at once
        
        Returns:
            Dictionary with paths to all visualizations
        """
        logger.info("\n" + "=" * 70)
        logger.info("🎨 CREATING ALL VISUALIZATIONS")
        logger.info("=" * 70)
        
        viz_paths = {}
        
        try:
            # 1. Sample images
            logger.info("\n1. Creating sample images visualization...")
            viz_paths['sample_images'] = self.visualize_sample_images(num_samples=12)
            
            # 2. Augmentation examples
            if config.USE_AUGMENTATION:
                logger.info("\n2. Creating augmentation visualization...")
                viz_paths['augmentation'] = self.visualize_augmentation(num_examples=3)
            else:
                logger.warning("\n2. Skipping augmentation (disabled in config)")
                
            logger.info("\n" + "=" * 70)
            logger.info("✅ ALL VISUALIZATIONS CREATED SUCCESSFULLY")
            logger.info("=" * 70)
            
            logger.info("\n📁 Visualization Files:")
            for key, path in viz_paths.items():
                if path:
                    logger.info(f"  • {key}: {path}")
            
        except Exception as e:
            logger.error(f"❌ Error creating visualizations: {e}")
            import traceback
            traceback.print_exc()
        
        return viz_paths
    
    def prepare_data(self, batch_size=None):
        """
        Complete pipeline - returns tf.data.Dataset objects
        
        Returns:
            train_dataset, val_dataset, test_dataset, steps_per_epoch, validation_steps
        """
        logger.info("=" * 70)
        logger.info("STARTING DATA PREPARATION")
        logger.info("=" * 70)
        
        # Load and split DataFrames only
        self.load_dataframe()
        self.split_data()
        
        # Create tf.data pipelines
        datasets = self.create_tf_datasets(batch_size=batch_size)
        
        logger.info("\n" + "=" * 70)
        logger.info("✅ DATA PREPARATION COMPLETE")
        logger.info("=" * 70)
        logger.info("💾 Memory usage: MINIMAL (streaming data)")
        logger.info("=" * 70)
        
        return datasets


def preprocess_image_for_inference(image_path):
    """
    Preprocess single image for inference
    
    Args:
        image_path: Path to image
        
    Returns:
        Preprocessed image array
    """
    import cv2
    
    img = cv2.imread(image_path)
    if img is None:
        img_array = np.fromfile(image_path, dtype=np.uint8)
        img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f"Cannot read: {image_path}")
    
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, config.IMG_SIZE, interpolation=cv2.INTER_LANCZOS4)
    img = img.astype(np.float32) / 255.0
    img = np.expand_dims(img, axis=0)
    
    return img


def setup_gpu():
    """Setup GPU configuration"""
    logger.info("=" * 60)
    logger.info("GPU SETUP")
    logger.info("=" * 60)
    
    if config.USE_GPU:
        gpus = tf.config.experimental.list_physical_devices('GPU')
        
        if gpus:
            logger.info(f"✅ Found {len(gpus)} GPU(s)")
            for i, gpu in enumerate(gpus):
                logger.info(f"   GPU {i}: {gpu.name}")
            
            if config.GPU_MEMORY_GROWTH:
                try:
                    for gpu in gpus:
                        tf.config.experimental.set_memory_growth(gpu, True)
                    logger.info("✅ GPU memory growth enabled")
                except RuntimeError as e:
                    logger.error(f"❌ GPU setup error: {e}")
            
            if config.MIXED_PRECISION:
                try:
                    from tensorflow.keras import mixed_precision
                    policy = mixed_precision.Policy('mixed_float16')
                    mixed_precision.set_global_policy(policy)
                    logger.info("✅ Mixed precision enabled")
                except Exception as e:
                    logger.warning(f"⚠️ Mixed precision unavailable: {e}")
        else:
            logger.warning("⚠️ No GPU! Running on CPU (slow)")
    else:
        logger.info("Running on CPU")
    
    logger.info("=" * 60)


if __name__ == "__main__":
    print("=" * 70)
    print("TESTING FAIRFACE DATA LOADER")
    print("=" * 70)
    
    setup_gpu()
    
    logger.info("\nInitializing loader...")
    loader = FairFaceDataLoader(use_balanced=True)
    
    try:
        # Prepare data (returns tf.data.Dataset)
        train_ds, val_ds, test_ds, steps_per_epoch, val_steps = loader.prepare_data()
        
        # Create all visualizations
        print("\n" + "=" * 70)
        print("CREATING VISUALIZATIONS")
        print("=" * 70)
        
        viz_paths = loader.create_all_visualizations()
        
        print("\n" + "=" * 70)
        print("✅ DATA LOADER TEST SUCCESSFUL")
        print("=" * 70)
        
        print("\n📊 Dataset Info:")
        print(f"   Train samples: {len(loader.train_df):,}")
        print(f"   Val samples: {len(loader.val_df):,}")
        print(f"   Test samples: {len(loader.test_df):,}")
        print(f"   Steps per epoch: {steps_per_epoch}")
        print(f"   Validation steps: {val_steps}")
        
        print("\n📁 Visualization Files Created:")
        for key, path in viz_paths.items():
            if path:
                print(f"   • {key}: {path}")
        
        print("\n✅ Ready for model training!")
        print("=" * 70)
        
    except Exception as e:
        logger.error(f"❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
        raise