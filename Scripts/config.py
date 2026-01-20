"""
Configuration file for FairFace CNN Project - OPTIMIZED VERSION
"""

import os

# =====================================================
# PATH CONFIGURATIONS
# =====================================================
BASE_DIR = r"C:\Users\iqbal\FairFace\Dataset"

# Data paths
TRAIN_DIR = os.path.join(BASE_DIR, "train")
TRAIN_LABELS_CSV = os.path.join(BASE_DIR, "train_labels.csv")
BALANCED_CSV = os.path.join(BASE_DIR, "balancing.csv")

# Output paths
MODEL_SAVE_DIR = os.path.join(BASE_DIR, "models")
LOGS_DIR = os.path.join(BASE_DIR, "logs")
OUTPUTS_DIR = os.path.join(BASE_DIR, "outputs")

# Create directories if not exist
os.makedirs(MODEL_SAVE_DIR, exist_ok=True)
os.makedirs(LOGS_DIR, exist_ok=True)
os.makedirs(OUTPUTS_DIR, exist_ok=True)

# =====================================================
# HUGGINGFACE FAIRFACE LABEL MAPPINGS
# =====================================================
# Official HuggingFace FairFace mappings
RACE_MAPPING = {
    0: "White",
    1: "Black",
    2: "Latino_Hispanic",
    3: "East Asian",
    4: "Southeast Asian",
    5: "Indian",
    6: "Middle Eastern"
}

GENDER_MAPPING = {
    0: "Male",
    1: "Female"
}

AGE_MAPPING = {
    0: "0-2",
    1: "3-9",
    2: "10-19",
    3: "20-29",
    4: "30-39",
    5: "40-49",
    6: "50-59",
    7: "60-69",
    8: "more than 70"
}

# Reverse mappings (string -> int)
RACE_TO_IDX = {v: k for k, v in RACE_MAPPING.items()}
GENDER_TO_IDX = {v: k for k, v in GENDER_MAPPING.items()}
AGE_TO_IDX = {v: k for k, v in AGE_MAPPING.items()}

# Inverse mappings (int -> string) - for compatibility
IDX_TO_RACE = RACE_MAPPING
IDX_TO_GENDER = GENDER_MAPPING
IDX_TO_AGE = AGE_MAPPING

# =====================================================
# DATA CONFIGURATIONS
# =====================================================
# Categories (ordered by HuggingFace index)
RACES = [RACE_MAPPING[i] for i in sorted(RACE_MAPPING.keys())]
GENDERS = [GENDER_MAPPING[i] for i in sorted(GENDER_MAPPING.keys())]
AGE_GROUPS = [AGE_MAPPING[i] for i in sorted(AGE_MAPPING.keys())]

# Number of classes
NUM_RACES = len(RACES)
NUM_GENDERS = len(GENDERS)
NUM_AGE_GROUPS = len(AGE_GROUPS)

# =====================================================
# IMAGE PREPROCESSING CONFIGURATIONS
# =====================================================
IMG_HEIGHT = 224
IMG_WIDTH = 224
IMG_CHANNELS = 3
IMG_SIZE = (IMG_HEIGHT, IMG_WIDTH)

# Normalization (ImageNet stats for transfer learning)
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

# =====================================================
# DATA AUGMENTATION CONFIGURATIONS (OPTIMIZED)
# =====================================================
USE_AUGMENTATION = True

AUGMENTATION_PARAMS = {
    'rotation_range': 15,
    'width_shift_range': 0.15,
    'height_shift_range': 0.15,
    'horizontal_flip': True,
    'zoom_range': 0.1,
    'shear_range': 0.05,
    'brightness_range': (0.8, 1.2),
    'fill_mode': 'nearest'
}

# =====================================================
# TRAINING CONFIGURATIONS (OPTIMIZED)
# =====================================================
# Data split
TRAIN_SPLIT = 0.8
TEST_SPLIT = 0.2
VALIDATION_SPLIT = 0.15

# Batch size
BATCH_SIZE = 32
VALIDATION_BATCH_SIZE = 32

# Training parameters
EPOCHS = 100
INITIAL_LEARNING_RATE = 0.0001
MIN_LEARNING_RATE = 1e-7

# Optimizer
OPTIMIZER = 'adam'
MOMENTUM = 0.9

# Learning rate schedule
LR_SCHEDULE = 'reduce_on_plateau'
LR_PATIENCE = 7
LR_FACTOR = 0.5

# Early stopping
EARLY_STOPPING = False
EARLY_STOPPING_PATIENCE = 30
EARLY_STOPPING_MIN_DELTA = 0.01

# =====================================================
# MODEL CONFIGURATIONS (OPTIMIZED FOR ACCURACY)
# =====================================================
MODEL_NAME = 'fairface_cnn_optimized'
USE_PRETRAINED = True
BASE_MODEL_NAME = 'efficientnetb0'

# Multi-task learning weights
LOSS_WEIGHTS = {
    'race_output': 1.0,
    'gender_output': 0.8,
    'age_output': 1.2
}

# Dropout rates
DROPOUT_RATE = 0.4
SPATIAL_DROPOUT_RATE = 0.2

# =====================================================
# CNN ARCHITECTURE CONFIGURATIONS
# =====================================================
CONV_LAYERS = [
    {'filters': 32, 'kernel_size': (3, 3), 'activation': 'relu'},
    {'filters': 64, 'kernel_size': (3, 3), 'activation': 'relu'},
    {'filters': 128, 'kernel_size': (3, 3), 'activation': 'relu'},
    {'filters': 256, 'kernel_size': (3, 3), 'activation': 'relu'},
    {'filters': 512, 'kernel_size': (3, 3), 'activation': 'relu'},
]

POOL_SIZE = (2, 2)
USE_BATCH_NORM = True
USE_GLOBAL_AVERAGE_POOLING = True
DENSE_LAYERS = [512, 256, 128]

# =====================================================
# CALLBACKS CONFIGURATIONS
# =====================================================
SAVE_BEST_ONLY = True
SAVE_WEIGHTS_ONLY = False
CHECKPOINT_MONITOR = 'val_loss'
CHECKPOINT_MODE = 'min'
TENSORBOARD_UPDATE_FREQ = 'epoch'

# =====================================================
# EVALUATION CONFIGURATIONS
# =====================================================
METRICS = ['accuracy']
CLASSIFICATION_REPORT = True
CONFUSION_MATRIX = True
SAVE_PREDICTIONS = True

# =====================================================
# INFERENCE CONFIGURATIONS
# =====================================================
PREDICTION_THRESHOLD = 0.5
INFERENCE_BATCH_SIZE = 32

# =====================================================
# CUDA CONFIGURATIONS
# =====================================================
USE_GPU = True
GPU_MEMORY_GROWTH = True
MIXED_PRECISION = True

CUDA_VERSION = "11.2"
CUDNN_VERSION = "8.1"
TF_VERSION = "2.10.1"

# =====================================================
# RANDOM SEED FOR REPRODUCIBILITY
# =====================================================
RANDOM_SEED = 42

# =====================================================
# LOGGING CONFIGURATIONS
# =====================================================
LOG_LEVEL = 'INFO'
LOG_FILE = os.path.join(LOGS_DIR, 'training.log')

# =====================================================
# DEBUGGING
# =====================================================
DEBUG_MODE = False
VERBOSE = 1

# =====================================================
# HELPER FUNCTIONS
# =====================================================
def get_model_path(model_name=None):
    """Get full path for model saving"""
    if model_name is None:
        model_name = MODEL_NAME
    return os.path.join(MODEL_SAVE_DIR, f"{model_name}.h5")

def get_checkpoint_path(model_name=None):
    """Get checkpoint path"""
    if model_name is None:
        model_name = MODEL_NAME
    return os.path.join(MODEL_SAVE_DIR, f"{model_name}_checkpoint.h5")

def convert_labels_to_string(df):
    """Convert integer labels to string labels"""
    df = df.copy()
    
    if df['race'].dtype in ['int64', 'int32']:
        df['race'] = df['race'].map(RACE_MAPPING)
    
    if df['gender'].dtype in ['int64', 'int32']:
        df['gender'] = df['gender'].map(GENDER_MAPPING)
    
    if df['age'].dtype in ['int64', 'int32']:
        df['age'] = df['age'].map(AGE_MAPPING)
    
    return df

def convert_labels_to_int(df):
    """Convert string labels to integer labels"""
    df = df.copy()
    
    if df['race'].dtype == 'object':
        df['race'] = df['race'].map(RACE_TO_IDX)
    
    if df['gender'].dtype == 'object':
        df['gender'] = df['gender'].map(GENDER_TO_IDX)
    
    if df['age'].dtype == 'object':
        df['age'] = df['age'].map(AGE_TO_IDX)
    
    return df

def print_config():
    """Print current configuration"""
    print("=" * 60)
    print("FAIRFACE CNN PROJECT CONFIGURATION (OPTIMIZED)")
    print("=" * 60)
    print(f"Dataset: HuggingFace FairFace v1.25")
    print(f"Image Size: {IMG_SIZE}")
    print(f"Batch Size: {BATCH_SIZE}")
    print(f"Epochs: {EPOCHS}")
    print(f"Learning Rate: {INITIAL_LEARNING_RATE}")
    print(f"Optimizer: {OPTIMIZER}")
    print(f"Use Augmentation: {USE_AUGMENTATION}")
    print(f"Use Pretrained: {USE_PRETRAINED}")
    if USE_PRETRAINED:
        print(f"Base Model: {BASE_MODEL_NAME}")
    print(f"Number of Races: {NUM_RACES}")
    print(f"Number of Genders: {NUM_GENDERS}")
    print(f"Number of Age Groups: {NUM_AGE_GROUPS}")
    print(f"Train Split: {TRAIN_SPLIT * 100}%")
    print(f"Test Split: {TEST_SPLIT * 100}%")
    print(f"Validation Split: {VALIDATION_SPLIT * 100}%")
    print(f"Model Save Path: {MODEL_SAVE_DIR}")
    print(f"Mixed Precision: {MIXED_PRECISION}")
    print("=" * 60)

if __name__ == "__main__":
    print_config()
    
    print("\nLabel Mappings:")
    print("\nRace:")
    for idx, label in RACE_MAPPING.items():
        print(f"  {idx}: {label}")
    
    print("\nGender:")
    for idx, label in GENDER_MAPPING.items():
        print(f"  {idx}: {label}")
    
    print("\nAge:")
    for idx, label in AGE_MAPPING.items():
        print(f"  {idx}: {label}")