"""
Generates detailed report with all visualizations and metrics
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report, confusion_matrix,
    accuracy_score, precision_recall_fscore_support
)
import tensorflow as tf
import logging
from tqdm import tqdm
from datetime import datetime

# Import config (assuming it's available)
try:
    import config
except ImportError:
    print("Warning: config.py not found, using default settings")
    class config:
        BASE_DIR = "."
        BALANCED_CSV = "balancing.csv"
        TRAIN_LABELS_CSV = "train_labels.csv"
        BATCH_SIZE = 32
        IMG_SIZE = (224, 224)
        OUTPUTS_DIR = "outputs"
        LOG_FILE = "evaluation.log"
        LOG_LEVEL = "INFO"
        
        RACE_MAPPING = {0: "White", 1: "Black", 2: "Latino_Hispanic", 3: "East Asian", 
                       4: "Southeast Asian", 5: "Indian", 6: "Middle Eastern"}
        GENDER_MAPPING = {0: "Male", 1: "Female"}
        AGE_MAPPING = {0: "0-2", 1: "3-9", 2: "10-19", 3: "20-29", 4: "30-39", 
                      5: "40-49", 6: "50-59", 7: "60-69", 8: "more than 70"}
        
        RACE_TO_IDX = {v: k for k, v in RACE_MAPPING.items()}
        GENDER_TO_IDX = {v: k for k, v in GENDER_MAPPING.items()}
        AGE_TO_IDX = {v: k for k, v in AGE_MAPPING.items()}
        
        IDX_TO_RACE = RACE_MAPPING
        IDX_TO_GENDER = GENDER_MAPPING
        IDX_TO_AGE = AGE_MAPPING
        
        NUM_RACES = len(RACE_MAPPING)
        NUM_GENDERS = len(GENDER_MAPPING)
        NUM_AGE_GROUPS = len(AGE_MAPPING)
        
        @staticmethod
        def get_model_path():
            return "fairface_cnn_optimized.h5"

# Setup logging - Format Simple (Hanya Pesan)
logging.basicConfig(
    level=logging.INFO,
    format='%(message)s',
    handlers=[logging.StreamHandler()]
)
logger = logging.getLogger(__name__)

# Create output directory
os.makedirs(config.OUTPUTS_DIR, exist_ok=True)

# Set plot style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")


def load_image(image_path, base_dir):
    """Load and preprocess single image"""
    full_path = tf.strings.join([base_dir, os.sep, image_path])
    img = tf.io.read_file(full_path)
    img = tf.image.decode_jpeg(img, channels=3)
    img = tf.image.resize(img, config.IMG_SIZE)
    img = tf.cast(img, tf.float32) / 255.0
    return img


def create_test_dataset(csv_path, base_dir, batch_size):
    """Create test dataset from CSV - USING ONLY 20% TEST DATA"""
    from sklearn.model_selection import train_test_split
    
    logger.info(f"Loading data from: {csv_path}")
    df = pd.read_csv(csv_path)
    
    # Convert labels if needed
    if df['race'].dtype != 'object':
        df['race'] = df['race'].map(config.RACE_MAPPING)
        df['gender'] = df['gender'].map(config.GENDER_MAPPING)
        df['age'] = df['age'].map(config.AGE_MAPPING)
    
    logger.info(f"Total samples in CSV: {len(df):,}")
    
    # IMPORTANT: Split data to get ONLY 20% test data
    # This ensures consistency with training split
    df['stratify_col'] = df['race'].astype(str) + '_' + df['gender'].astype(str)
    
    # Split: 80% for training (not used here) and 20% for testing
    _, test_df = train_test_split(
        df,
        test_size=0.2,  # 20% for test
        random_state=42,  # Same seed as training
        stratify=df['stratify_col']
    )
    
    logger.info(f"Using TEST DATA ONLY: {len(test_df):,} samples (20% of total)")
    logger.info(f"Skipped training data: {len(df) - len(test_df):,} samples (80%)")
    
    # Use test_df instead of df
    df = test_df
    
    # Extract labels
    race_labels = df['race'].map(config.RACE_TO_IDX).values
    gender_labels = df['gender'].map(config.GENDER_TO_IDX).values
    age_labels = df['age'].map(config.AGE_TO_IDX).values
    
    # Convert to categorical
    race_labels_cat = tf.keras.utils.to_categorical(race_labels, config.NUM_RACES)
    gender_labels_cat = tf.keras.utils.to_categorical(gender_labels, config.NUM_GENDERS)
    age_labels_cat = tf.keras.utils.to_categorical(age_labels, config.NUM_AGE_GROUPS)
    
    # Create dataset
    dataset = tf.data.Dataset.from_tensor_slices((
        df['file'].values,
        {
            'race_output': race_labels_cat,
            'gender_output': gender_labels_cat,
            'age_output': age_labels_cat
        }
    ))
    
    def load_and_preprocess(path, labels):
        img = load_image(path, base_dir)
        return img, labels
    
    dataset = dataset.map(load_and_preprocess, num_parallel_calls=tf.data.AUTOTUNE)
    dataset = dataset.batch(batch_size)
    dataset = dataset.prefetch(tf.data.AUTOTUNE)
    
    return dataset, len(df), (race_labels, gender_labels, age_labels), df


class ComprehensiveEvaluator:
    """Comprehensive model evaluator with all visualizations"""
    
    def __init__(self, model, test_dataset, num_samples, true_labels, df):
        self.model = model
        self.test_dataset = test_dataset
        self.num_samples = num_samples
        self.df = df
        self.y_true = {
            'race': true_labels[0],
            'gender': true_labels[1],
            'age': true_labels[2]
        }
        self.predictions = None
        self.y_pred = None
        self.history = None
    
    def predict(self):
        """Generate predictions on test data"""
        logger.info("=" * 70)
        logger.info("GENERATING PREDICTIONS")
        logger.info("=" * 70)
        
        race_preds = []
        gender_preds = []
        age_preds = []
        
        steps = (self.num_samples + config.BATCH_SIZE - 1) // config.BATCH_SIZE
        
        logger.info(f"Predicting on {self.num_samples:,} samples...")
        
        for batch_x, _ in tqdm(self.test_dataset, total=steps, desc="Predicting"):
            predictions = self.model.predict(batch_x, verbose=0)
            race_preds.append(predictions[0])
            gender_preds.append(predictions[1])
            age_preds.append(predictions[2])
        
        # Concatenate predictions
        self.predictions = [
            np.concatenate(race_preds),
            np.concatenate(gender_preds),
            np.concatenate(age_preds)
        ]
        
        # Convert to class labels
        self.y_pred = {
            'race': np.argmax(self.predictions[0], axis=1),
            'gender': np.argmax(self.predictions[1], axis=1),
            'age': np.argmax(self.predictions[2], axis=1)
        }
        
        logger.info("Predictions generated successfully")
        return self.predictions
    
    def plot_data_distribution(self):
        """1. Data Visualization - Distribution of labels"""
        logger.info("\n[1/8] Creating data distribution visualization...")
        
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        
        # Race distribution
        race_counts = self.df['race'].value_counts()
        axes[0].bar(range(len(race_counts)), race_counts.values, color='steelblue', alpha=0.8)
        axes[0].set_xticks(range(len(race_counts)))
        axes[0].set_xticklabels(race_counts.index, rotation=45, ha='right')
        axes[0].set_title('Race Distribution', fontsize=14, fontweight='bold')
        axes[0].set_ylabel('Count', fontsize=12)
        axes[0].grid(axis='y', alpha=0.3)
        for i, v in enumerate(race_counts.values):
            axes[0].text(i, v, str(v), ha='center', va='bottom')
        
        # Gender distribution
        gender_counts = self.df['gender'].value_counts()
        axes[1].bar(range(len(gender_counts)), gender_counts.values, color='coral', alpha=0.8)
        axes[1].set_xticks(range(len(gender_counts)))
        axes[1].set_xticklabels(gender_counts.index, rotation=45, ha='right')
        axes[1].set_title('Gender Distribution', fontsize=14, fontweight='bold')
        axes[1].set_ylabel('Count', fontsize=12)
        axes[1].grid(axis='y', alpha=0.3)
        for i, v in enumerate(gender_counts.values):
            axes[1].text(i, v, str(v), ha='center', va='bottom')
        
        # Age distribution
        age_counts = self.df['age'].value_counts().sort_index()
        axes[2].bar(range(len(age_counts)), age_counts.values, color='mediumseagreen', alpha=0.8)
        axes[2].set_xticks(range(len(age_counts)))
        axes[2].set_xticklabels(age_counts.index, rotation=45, ha='right')
        axes[2].set_title('Age Distribution', fontsize=14, fontweight='bold')
        axes[2].set_ylabel('Count', fontsize=12)
        axes[2].grid(axis='y', alpha=0.3)
        for i, v in enumerate(age_counts.values):
            axes[2].text(i, v, str(v), ha='center', va='bottom')
        
        plt.tight_layout()
        save_path = os.path.join(config.OUTPUTS_DIR, '1_data_distribution.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        logger.info(f"✓ Saved: {save_path}")
    
    def plot_sample_images(self):
        """2. Sample Images from Dataset"""
        logger.info("\n[2/8] Creating sample images visualization...")
        
        # Select random samples
        np.random.seed(42)
        sample_indices = np.random.choice(len(self.df), 12, replace=False)
        
        fig, axes = plt.subplots(3, 4, figsize=(16, 12))
        axes = axes.flatten()
        
        for idx, sample_idx in enumerate(sample_indices):
            # Load image
            img_path = os.path.join(config.BASE_DIR, self.df.iloc[sample_idx]['file'])
            try:
                img = plt.imread(img_path)
                axes[idx].imshow(img)
                axes[idx].axis('off')
                
                # Add labels
                race = self.df.iloc[sample_idx]['race']
                gender = self.df.iloc[sample_idx]['gender']
                age = self.df.iloc[sample_idx]['age']
                
                title = f"{race}\n{gender}, {age}"
                axes[idx].set_title(title, fontsize=10, fontweight='bold')
            except:
                axes[idx].text(0.5, 0.5, 'Image not found', ha='center', va='center')
                axes[idx].axis('off')
        
        plt.suptitle('Sample Images from Dataset', fontsize=16, fontweight='bold', y=1.00)
        plt.tight_layout()
        save_path = os.path.join(config.OUTPUTS_DIR, '2_sample_images.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        logger.info(f"✓ Saved: {save_path}")
    
    def plot_training_history(self, history_path=None):
        """3. Training History Visualization"""
        logger.info("\n[3/8] Creating training history visualization...")
        
        # Try to load history from CSV
        csv_files = [f for f in os.listdir(config.OUTPUTS_DIR.replace('outputs', 'logs')) 
                     if f.startswith('training_log_') and f.endswith('.csv')]
        
        if not csv_files:
            logger.warning("No training history found, skipping this visualization")
            return
        
        # Load the most recent history
        history_file = os.path.join(config.OUTPUTS_DIR.replace('outputs', 'logs'), sorted(csv_files)[-1])
        history_df = pd.read_csv(history_file)
        
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        
        # Overall Loss
        axes[0, 0].plot(history_df['loss'], label='Training Loss', linewidth=2)
        axes[0, 0].plot(history_df['val_loss'], label='Validation Loss', linewidth=2)
        axes[0, 0].set_title('Model Loss Over Epochs', fontsize=14, fontweight='bold')
        axes[0, 0].set_xlabel('Epoch', fontsize=12)
        axes[0, 0].set_ylabel('Loss', fontsize=12)
        axes[0, 0].legend(fontsize=10)
        axes[0, 0].grid(alpha=0.3)
        
        # Race Accuracy
        axes[0, 1].plot(history_df['race_output_accuracy'], label='Training Accuracy', linewidth=2)
        axes[0, 1].plot(history_df['val_race_output_accuracy'], label='Validation Accuracy', linewidth=2)
        axes[0, 1].set_title('Race Classification Accuracy', fontsize=14, fontweight='bold')
        axes[0, 1].set_xlabel('Epoch', fontsize=12)
        axes[0, 1].set_ylabel('Accuracy', fontsize=12)
        axes[0, 1].legend(fontsize=10)
        axes[0, 1].grid(alpha=0.3)
        
        # Gender Accuracy
        axes[1, 0].plot(history_df['gender_output_accuracy'], label='Training Accuracy', linewidth=2)
        axes[1, 0].plot(history_df['val_gender_output_accuracy'], label='Validation Accuracy', linewidth=2)
        axes[1, 0].set_title('Gender Classification Accuracy', fontsize=14, fontweight='bold')
        axes[1, 0].set_xlabel('Epoch', fontsize=12)
        axes[1, 0].set_ylabel('Accuracy', fontsize=12)
        axes[1, 0].legend(fontsize=10)
        axes[1, 0].grid(alpha=0.3)
        
        # Age Accuracy
        axes[1, 1].plot(history_df['age_output_accuracy'], label='Training Accuracy', linewidth=2)
        axes[1, 1].plot(history_df['val_age_output_accuracy'], label='Validation Accuracy', linewidth=2)
        axes[1, 1].set_title('Age Classification Accuracy', fontsize=14, fontweight='bold')
        axes[1, 1].set_xlabel('Epoch', fontsize=12)
        axes[1, 1].set_ylabel('Accuracy', fontsize=12)
        axes[1, 1].legend(fontsize=10)
        axes[1, 1].grid(alpha=0.3)
        
        plt.suptitle('Training History', fontsize=16, fontweight='bold', y=1.00)
        plt.tight_layout()
        save_path = os.path.join(config.OUTPUTS_DIR, '3_training_history.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        logger.info(f"✓ Saved: {save_path}")
    
    def plot_confusion_matrices(self):
        """4. Confusion Matrices"""
        logger.info("\n[4/8] Creating confusion matrices...")
        
        if self.predictions is None:
            self.predict()
        
        fig, axes = plt.subplots(1, 3, figsize=(20, 6))
        
        # Race
        race_cm = confusion_matrix(self.y_true['race'], self.y_pred['race'])
        race_labels = list(config.RACE_TO_IDX.keys())
        sns.heatmap(race_cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=race_labels, yticklabels=race_labels, ax=axes[0],
                    cbar_kws={'label': 'Count'})
        axes[0].set_title('Race Confusion Matrix', fontsize=14, fontweight='bold')
        axes[0].set_ylabel('True Label', fontsize=12)
        axes[0].set_xlabel('Predicted Label', fontsize=12)
        plt.setp(axes[0].get_xticklabels(), rotation=45, ha='right')
        plt.setp(axes[0].get_yticklabels(), rotation=0)
        
        # Gender
        gender_cm = confusion_matrix(self.y_true['gender'], self.y_pred['gender'])
        gender_labels = list(config.GENDER_TO_IDX.keys())
        sns.heatmap(gender_cm, annot=True, fmt='d', cmap='Greens',
                    xticklabels=gender_labels, yticklabels=gender_labels, ax=axes[1],
                    cbar_kws={'label': 'Count'})
        axes[1].set_title('Gender Confusion Matrix', fontsize=14, fontweight='bold')
        axes[1].set_ylabel('True Label', fontsize=12)
        axes[1].set_xlabel('Predicted Label', fontsize=12)
        
        # Age
        age_cm = confusion_matrix(self.y_true['age'], self.y_pred['age'])
        age_labels = list(config.AGE_TO_IDX.keys())
        sns.heatmap(age_cm, annot=True, fmt='d', cmap='Oranges',
                    xticklabels=age_labels, yticklabels=age_labels, ax=axes[2],
                    cbar_kws={'label': 'Count'})
        axes[2].set_title('Age Confusion Matrix', fontsize=14, fontweight='bold')
        axes[2].set_ylabel('True Label', fontsize=12)
        axes[2].set_xlabel('Predicted Label', fontsize=12)
        plt.setp(axes[2].get_xticklabels(), rotation=45, ha='right')
        
        plt.tight_layout()
        save_path = os.path.join(config.OUTPUTS_DIR, '4_confusion_matrices.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        logger.info(f"✓ Saved: {save_path}")
    
    def plot_sample_predictions(self):
        """5. Sample Predictions Visualization"""
        logger.info("\n[5/8] Creating sample predictions visualization...")
        
        if self.predictions is None:
            self.predict()
        
        # Select samples with correct and incorrect predictions
        correct_indices = []
        incorrect_indices = []
        
        for i in range(len(self.y_true['race'])):
            all_correct = (self.y_true['race'][i] == self.y_pred['race'][i] and
                          self.y_true['gender'][i] == self.y_pred['gender'][i] and
                          self.y_true['age'][i] == self.y_pred['age'][i])
            
            if all_correct:
                correct_indices.append(i)
            else:
                incorrect_indices.append(i)
        
        # Select samples
        np.random.seed(42)
        selected_correct = np.random.choice(correct_indices, min(6, len(correct_indices)), replace=False)
        selected_incorrect = np.random.choice(incorrect_indices, min(6, len(incorrect_indices)), replace=False)
        
        fig, axes = plt.subplots(2, 6, figsize=(20, 7))
        
        # Correct predictions
        for idx, sample_idx in enumerate(selected_correct):
            img_path = os.path.join(config.BASE_DIR, self.df.iloc[sample_idx]['file'])
            try:
                img = plt.imread(img_path)
                axes[0, idx].imshow(img)
                axes[0, idx].axis('off')
                
                true_race = config.IDX_TO_RACE[self.y_true['race'][sample_idx]]
                pred_race = config.IDX_TO_RACE[self.y_pred['race'][sample_idx]]
                true_gender = config.IDX_TO_GENDER[self.y_true['gender'][sample_idx]]
                pred_gender = config.IDX_TO_GENDER[self.y_pred['gender'][sample_idx]]
                true_age = config.IDX_TO_AGE[self.y_true['age'][sample_idx]]
                pred_age = config.IDX_TO_AGE[self.y_pred['age'][sample_idx]]
                
                conf_race = self.predictions[0][sample_idx].max() * 100
                conf_gender = self.predictions[1][sample_idx].max() * 100
                conf_age = self.predictions[2][sample_idx].max() * 100
                
                title = f"True: {true_race[:10]}, {true_gender}, {true_age}\n"
                title += f"Pred: {pred_race[:10]}, {pred_gender}, {pred_age}\n"
                title += f"Conf: {conf_race:.0f}%, {conf_gender:.0f}%, {conf_age:.0f}%"
                axes[0, idx].set_title(title, fontsize=8, color='green')
            except:
                axes[0, idx].axis('off')
        
        # Incorrect predictions
        for idx, sample_idx in enumerate(selected_incorrect):
            img_path = os.path.join(config.BASE_DIR, self.df.iloc[sample_idx]['file'])
            try:
                img = plt.imread(img_path)
                axes[1, idx].imshow(img)
                axes[1, idx].axis('off')
                
                true_race = config.IDX_TO_RACE[self.y_true['race'][sample_idx]]
                pred_race = config.IDX_TO_RACE[self.y_pred['race'][sample_idx]]
                true_gender = config.IDX_TO_GENDER[self.y_true['gender'][sample_idx]]
                pred_gender = config.IDX_TO_GENDER[self.y_pred['gender'][sample_idx]]
                true_age = config.IDX_TO_AGE[self.y_true['age'][sample_idx]]
                pred_age = config.IDX_TO_AGE[self.y_pred['age'][sample_idx]]
                
                conf_race = self.predictions[0][sample_idx].max() * 100
                conf_gender = self.predictions[1][sample_idx].max() * 100
                conf_age = self.predictions[2][sample_idx].max() * 100
                
                title = f"True: {true_race[:10]}, {true_gender}, {true_age}\n"
                title += f"Pred: {pred_race[:10]}, {pred_gender}, {pred_age}\n"
                title += f"Conf: {conf_race:.0f}%, {conf_gender:.0f}%, {conf_age:.0f}%"
                axes[1, idx].set_title(title, fontsize=8, color='red')
            except:
                axes[1, idx].axis('off')
        
        axes[0, 0].text(-0.5, 0.5, 'CORRECT\nPREDICTIONS', 
                       transform=axes[0, 0].transAxes,
                       fontsize=12, fontweight='bold', color='green',
                       ha='right', va='center', rotation=90)
        
        axes[1, 0].text(-0.5, 0.5, 'INCORRECT\nPREDICTIONS', 
                       transform=axes[1, 0].transAxes,
                       fontsize=12, fontweight='bold', color='red',
                       ha='right', va='center', rotation=90)
        
        plt.suptitle('Sample Predictions', fontsize=16, fontweight='bold')
        plt.tight_layout()
        save_path = os.path.join(config.OUTPUTS_DIR, '5_sample_predictions.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        logger.info(f"✓ Saved: {save_path}")
    
    def plot_performance_metrics(self):
        """6. Performance Metrics per Category"""
        logger.info("\n[6/8] Creating performance metrics visualization...")
        
        if self.predictions is None:
            self.predict()
        
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        
        # Calculate per-class metrics
        tasks = ['race', 'gender', 'age']
        labels_dict = {
            'race': list(config.RACE_TO_IDX.keys()),
            'gender': list(config.GENDER_TO_IDX.keys()),
            'age': list(config.AGE_TO_IDX.keys())
        }
        
        for idx, task in enumerate(tasks):
            labels = labels_dict[task]
            
            # Calculate metrics per class
            accuracies = []
            precisions = []
            recalls = []
            f1_scores = []
            
            for class_idx in range(len(labels)):
                # Get samples for this class
                mask = self.y_true[task] == class_idx
                if mask.sum() == 0:
                    continue
                
                class_true = self.y_true[task][mask]
                class_pred = self.y_pred[task][mask]
                
                # Calculate metrics
                acc = accuracy_score(class_true, class_pred)
                
                # For precision/recall, we need binary classification
                binary_true = (class_true == class_idx).astype(int)
                binary_pred = (class_pred == class_idx).astype(int)
                
                if binary_true.sum() > 0:
                    prec = precision_recall_fscore_support(
                        binary_true, binary_pred, average='binary', zero_division=0
                    )[0]
                    rec = precision_recall_fscore_support(
                        binary_true, binary_pred, average='binary', zero_division=0
                    )[1]
                    f1 = precision_recall_fscore_support(
                        binary_true, binary_pred, average='binary', zero_division=0
                    )[2]
                else:
                    prec = rec = f1 = 0
                
                accuracies.append(acc * 100)
                precisions.append(prec * 100)
                recalls.append(rec * 100)
                f1_scores.append(f1 * 100)
            
            # Plot
            x = np.arange(len(labels))
            width = 0.2
            
            axes[idx].bar(x - 1.5*width, accuracies, width, label='Accuracy', alpha=0.8)
            axes[idx].bar(x - 0.5*width, precisions, width, label='Precision', alpha=0.8)
            axes[idx].bar(x + 0.5*width, recalls, width, label='Recall', alpha=0.8)
            axes[idx].bar(x + 1.5*width, f1_scores, width, label='F1-Score', alpha=0.8)
            
            axes[idx].set_xlabel('Class', fontsize=12)
            axes[idx].set_ylabel('Score (%)', fontsize=12)
            axes[idx].set_title(f'{task.capitalize()} Performance per Class', 
                              fontsize=14, fontweight='bold')
            axes[idx].set_xticks(x)
            axes[idx].set_xticklabels(labels, rotation=45, ha='right')
            axes[idx].legend(fontsize=10)
            axes[idx].grid(axis='y', alpha=0.3)
            axes[idx].set_ylim([0, 105])
        
        plt.tight_layout()
        save_path = os.path.join(config.OUTPUTS_DIR, '6_performance_metrics.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        logger.info(f"✓ Saved: {save_path}")
    
    def generate_classification_reports(self):
        """7. Classification Reports"""
        logger.info("\n[7/8] Generating classification reports...")
        
        if self.predictions is None:
            self.predict()
        
        reports = {}
        
        # Race
        race_labels = list(config.RACE_TO_IDX.keys())
        reports['race'] = classification_report(
            self.y_true['race'], self.y_pred['race'],
            target_names=race_labels, zero_division=0
        )
        
        # Gender
        gender_labels = list(config.GENDER_TO_IDX.keys())
        reports['gender'] = classification_report(
            self.y_true['gender'], self.y_pred['gender'],
            target_names=gender_labels, zero_division=0
        )
        
        # Age
        age_labels = list(config.AGE_TO_IDX.keys())
        reports['age'] = classification_report(
            self.y_true['age'], self.y_pred['age'],
            target_names=age_labels, zero_division=0
        )
        
        # Save to file
        save_path = os.path.join(config.OUTPUTS_DIR, '7_classification_reports.txt')
        with open(save_path, 'w', encoding='utf-8') as f:
            f.write("=" * 80 + "\n")
            f.write("COMPREHENSIVE EVALUATION REPORT\n")
            f.write("FairFace CNN Multi-Task Classification\n")
            f.write("=" * 80 + "\n\n")
            f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Total Samples: {self.num_samples:,}\n\n")
            
            f.write("=" * 80 + "\n")
            f.write("RACE CLASSIFICATION REPORT\n")
            f.write("=" * 80 + "\n")
            f.write(reports['race'] + "\n\n")
            
            f.write("=" * 80 + "\n")
            f.write("GENDER CLASSIFICATION REPORT\n")
            f.write("=" * 80 + "\n")
            f.write(reports['gender'] + "\n\n")
            
            f.write("=" * 80 + "\n")
            f.write("AGE CLASSIFICATION REPORT\n")
            f.write("=" * 80 + "\n")
            f.write(reports['age'] + "\n")
        
        logger.info(f"✓ Saved: {save_path}")
        
        return reports
    
    def save_predictions(self):
        """8. Save Predictions to CSV"""
        logger.info("\n[8/8] Saving predictions to CSV...")
        
        if self.predictions is None:
            self.predict()
        
        predictions_df = pd.DataFrame({
            'file': self.df['file'].values,
            'true_race': [config.IDX_TO_RACE[idx] for idx in self.y_true['race']],
            'pred_race': [config.IDX_TO_RACE[idx] for idx in self.y_pred['race']],
            'true_gender': [config.IDX_TO_GENDER[idx] for idx in self.y_true['gender']],
            'pred_gender': [config.IDX_TO_GENDER[idx] for idx in self.y_pred['gender']],
            'true_age': [config.IDX_TO_AGE[idx] for idx in self.y_true['age']],
            'pred_age': [config.IDX_TO_AGE[idx] for idx in self.y_pred['age']],
            'race_confidence': np.max(self.predictions[0], axis=1),
            'gender_confidence': np.max(self.predictions[1], axis=1),
            'age_confidence': np.max(self.predictions[2], axis=1),
            'race_correct': self.y_true['race'] == self.y_pred['race'],
            'gender_correct': self.y_true['gender'] == self.y_pred['gender'],
            'age_correct': self.y_true['age'] == self.y_pred['age'],
            'all_correct': ((self.y_true['race'] == self.y_pred['race']) & 
                          (self.y_true['gender'] == self.y_pred['gender']) & 
                          (self.y_true['age'] == self.y_pred['age']))
        })
        
        save_path = os.path.join(config.OUTPUTS_DIR, '8_predictions.csv')
        predictions_df.to_csv(save_path, index=False)
        logger.info(f"✓ Saved: {save_path}")
        
        return predictions_df
    
    def generate_summary_report(self):
        """Generate final summary report"""
        logger.info("\nGenerating summary report...")
        
        if self.predictions is None:
            self.predict()
        
        # Calculate overall metrics
        race_acc = accuracy_score(self.y_true['race'], self.y_pred['race'])
        gender_acc = accuracy_score(self.y_true['gender'], self.y_pred['gender'])
        age_acc = accuracy_score(self.y_true['age'], self.y_pred['age'])
        
        # Calculate per-task precision, recall, f1
        race_metrics = precision_recall_fscore_support(
            self.y_true['race'], self.y_pred['race'], average='weighted', zero_division=0
        )
        gender_metrics = precision_recall_fscore_support(
            self.y_true['gender'], self.y_pred['gender'], average='weighted', zero_division=0
        )
        age_metrics = precision_recall_fscore_support(
            self.y_true['age'], self.y_pred['age'], average='weighted', zero_division=0
        )
        
        summary = {
            'race': {
                'accuracy': race_acc,
                'precision': race_metrics[0],
                'recall': race_metrics[1],
                'f1_score': race_metrics[2]
            },
            'gender': {
                'accuracy': gender_acc,
                'precision': gender_metrics[0],
                'recall': gender_metrics[1],
                'f1_score': gender_metrics[2]
            },
            'age': {
                'accuracy': age_acc,
                'precision': age_metrics[0],
                'recall': age_metrics[1],
                'f1_score': age_metrics[2]
            }
        }
        
        # Save summary
        save_path = os.path.join(config.OUTPUTS_DIR, '0_summary_report.txt')
        with open(save_path, 'w', encoding='utf-8') as f:
            f.write("=" * 80 + "\n")
            f.write("FAIRFACE CNN - COMPREHENSIVE EVALUATION SUMMARY\n")
            f.write("=" * 80 + "\n\n")
            f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Total Samples: {self.num_samples:,}\n\n")
            
            f.write("=" * 80 + "\n")
            f.write("OVERALL PERFORMANCE METRICS\n")
            f.write("=" * 80 + "\n\n")
            
            f.write("Race Classification:\n")
            f.write(f"  Accuracy:  {summary['race']['accuracy']*100:6.2f}%\n")
            f.write(f"  Precision: {summary['race']['precision']:6.4f}\n")
            f.write(f"  Recall:    {summary['race']['recall']:6.4f}\n")
            f.write(f"  F1-Score:  {summary['race']['f1_score']:6.4f}\n\n")
            
            f.write("Gender Classification:\n")
            f.write(f"  Accuracy:  {summary['gender']['accuracy']*100:6.2f}%\n")
            f.write(f"  Precision: {summary['gender']['precision']:6.4f}\n")
            f.write(f"  Recall:    {summary['gender']['recall']:6.4f}\n")
            f.write(f"  F1-Score:  {summary['gender']['f1_score']:6.4f}\n\n")
            
            f.write("Age Classification:\n")
            f.write(f"  Accuracy:  {summary['age']['accuracy']*100:6.2f}%\n")
            f.write(f"  Precision: {summary['age']['precision']:6.4f}\n")
            f.write(f"  Recall:    {summary['age']['recall']:6.4f}\n")
            f.write(f"  F1-Score:  {summary['age']['f1_score']:6.4f}\n\n")
            
            avg_acc = (summary['race']['accuracy'] + summary['gender']['accuracy'] + 
                      summary['age']['accuracy']) / 3
            f.write("=" * 80 + "\n")
            f.write(f"AVERAGE ACCURACY: {avg_acc*100:.2f}%\n")
            f.write("=" * 80 + "\n\n")
            
            f.write("Generated Files:\n")
            f.write("  1. Data Distribution (1_data_distribution.png)\n")
            f.write("  2. Sample Images (2_sample_images.png)\n")
            f.write("  3. Training History (3_training_history.png)\n")
            f.write("  4. Confusion Matrices (4_confusion_matrices.png)\n")
            f.write("  5. Sample Predictions (5_sample_predictions.png)\n")
            f.write("  6. Performance Metrics (6_performance_metrics.png)\n")
            f.write("  7. Classification Reports (7_classification_reports.txt)\n")
            f.write("  8. Predictions CSV (8_predictions.csv)\n")
            f.write("  9. This Summary (0_summary_report.txt)\n\n")
        
        logger.info(f"✓ Saved: {save_path}")
        
        return summary
    
    def run_comprehensive_evaluation(self):
        """Run all evaluation steps"""
        logger.info("\n" + "=" * 80)
        logger.info("STARTING COMPREHENSIVE EVALUATION")
        logger.info("=" * 80 + "\n")
        
        # Run all visualizations
        self.plot_data_distribution()
        self.plot_sample_images()
        self.plot_training_history()
        self.plot_confusion_matrices()
        self.plot_sample_predictions()
        self.plot_performance_metrics()
        self.generate_classification_reports()
        self.save_predictions()
        summary = self.generate_summary_report()
        
        logger.info("\n" + "=" * 80)
        logger.info("COMPREHENSIVE EVALUATION COMPLETE!")
        logger.info("=" * 80)
        logger.info(f"\nAll outputs saved to: {config.OUTPUTS_DIR}\n")
        
        # Print summary
        print("\n" + "=" * 80)
        print("EVALUATION SUMMARY")
        print("=" * 80)
        print(f"\nRace Accuracy:   {summary['race']['accuracy']*100:6.2f}%")
        print(f"Gender Accuracy: {summary['gender']['accuracy']*100:6.2f}%")
        print(f"Age Accuracy:    {summary['age']['accuracy']*100:6.2f}%")
        
        avg_acc = (summary['race']['accuracy'] + summary['gender']['accuracy'] + 
                  summary['age']['accuracy']) / 3
        print(f"\nAverage Accuracy: {avg_acc*100:.2f}%")
        print("=" * 80 + "\n")
        
        return summary


def main():
    """Main function"""
    logger.info("=" * 80)
    logger.info("FAIRFACE CNN - COMPREHENSIVE EVALUATION")
    logger.info("=" * 80)
    
    # Load model
    model_path = config.get_model_path()
    logger.info(f"\nLoading model: {model_path}")
    
    if not os.path.exists(model_path):
        logger.error(f"Model not found: {model_path}")
        logger.info("Please train model first: python train.py")
        return
    
    model = tf.keras.models.load_model(model_path)
    logger.info("Model loaded successfully")
    
    # Create test dataset
    csv_path = config.BALANCED_CSV if os.path.exists(config.BALANCED_CSV) else config.TRAIN_LABELS_CSV
    test_dataset, num_samples, true_labels, df = create_test_dataset(
        csv_path, config.BASE_DIR, config.BATCH_SIZE
    )
    
    # Run comprehensive evaluation
    evaluator = ComprehensiveEvaluator(model, test_dataset, num_samples, true_labels, df)
    summary = evaluator.run_comprehensive_evaluation()
    
    return evaluator, summary


if __name__ == "__main__":
    try:
        evaluator, summary = main()
    except Exception as e:
        logger.error(f"Evaluation failed: {e}")
        import traceback
        traceback.print_exc()
        raise