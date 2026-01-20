"""
Download FairFace from HuggingFace
"""

import os
import pandas as pd
from PIL import Image
from datasets import load_dataset
from tqdm import tqdm
import json
import sys

# Import config for consistency
try:
    import config
    USE_CONFIG = True
except ImportError:
    print("âš ï¸  config.py not found, using hardcoded paths")
    USE_CONFIG = False

# =====================================================
# CONFIGURATION
# =====================================================
if USE_CONFIG:
    OUTPUT_DIR = config.BASE_DIR
    TRAIN_DIR = config.TRAIN_DIR
    CSV_OUTPUT = config.TRAIN_LABELS_CSV
else:
    OUTPUT_DIR = r"C:\Users\iqbal\FairFace\Dataset"
    TRAIN_DIR = os.path.join(OUTPUT_DIR, "train")
    CSV_OUTPUT = os.path.join(OUTPUT_DIR, "train_labels.csv")

PROGRESS_FILE = os.path.join(OUTPUT_DIR, "download_progress.json")

# Image quality settings
IMAGE_QUALITY = 95
IMAGE_SIZE = (224, 224)  # Resize to training size for consistency

# Create directories
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(TRAIN_DIR, exist_ok=True)

print("=" * 70)
print("FAIRFACE DATASET DOWNLOAD - OPTIMIZED VERSION")
print("=" * 70)
print(f"Output Directory: {OUTPUT_DIR}")
print(f"Image Size: {IMAGE_SIZE}")
print(f"JPEG Quality: {IMAGE_QUALITY}")
print("=" * 70)

# =====================================================
# LABEL MAPPINGS (Must match config.py)
# =====================================================
if USE_CONFIG:
    RACE_MAPPING = config.RACE_MAPPING
    GENDER_MAPPING = config.GENDER_MAPPING
    AGE_MAPPING = config.AGE_MAPPING
else:
    RACE_MAPPING = {
        0: "White", 1: "Black", 2: "Latino_Hispanic",
        3: "East Asian", 4: "Southeast Asian",
        5: "Indian", 6: "Middle Eastern"
    }
    GENDER_MAPPING = {0: "Male", 1: "Female"}
    AGE_MAPPING = {
        0: "0-2", 1: "3-9", 2: "10-19", 3: "20-29",
        4: "30-39", 5: "40-49", 6: "50-59",
        7: "60-69", 8: "more than 70"
    }

# =====================================================
# PROGRESS TRACKING
# =====================================================
def load_progress():
    """Load download progress for resume capability"""
    if os.path.exists(PROGRESS_FILE):
        try:
            with open(PROGRESS_FILE, 'r') as f:
                return json.load(f)
        except:
            return {'completed': 0, 'csv_data': []}
    return {'completed': 0, 'csv_data': []}

def save_progress(completed, csv_data):
    """Save download progress"""
    try:
        with open(PROGRESS_FILE, 'w') as f:
            json.dump({
                'completed': completed,
                'csv_data': csv_data
            }, f)
    except Exception as e:
        print(f"âš ï¸  Failed to save progress: {e}")

# Load existing progress
progress = load_progress()
start_idx = progress['completed']
csv_data = progress['csv_data']

if start_idx > 0:
    print(f"\nðŸ“‚ Resuming from image {start_idx:,}")
else:
    print(f"\nðŸ“‚ Starting fresh download")

# =====================================================
# STEP 1: DOWNLOAD DATASET FROM HUGGINGFACE
# =====================================================
print("\n" + "=" * 70)
print("STEP 1: LOADING DATASET FROM HUGGINGFACE")
print("=" * 70)

if start_idx == 0:
    print("â³ First download may take 10-30 minutes")
    print("ðŸ“¦ Dataset will be cached for faster subsequent runs")

try:
    # Load dataset
    print("\nðŸ”„ Connecting to HuggingFace...")
    dataset = load_dataset(
        "HuggingFaceM4/FairFace",
        "1.25",
        split="train",
        trust_remote_code=True
    )
    
    total_samples = len(dataset)
    print(f"âœ… Dataset loaded successfully!")
    print(f"   Total samples: {total_samples:,}")
    
    if start_idx > 0:
        print(f"   Already processed: {start_idx:,}")
        print(f"   Remaining: {total_samples - start_idx:,}")
    
    # Verify dataset features
    print(f"\nðŸ“Š Dataset features:")
    for feature_name in dataset.features:
        print(f"   - {feature_name}: {dataset.features[feature_name]}")

except Exception as e:
    print(f"\nâŒ Error loading dataset: {e}")
    print("\nðŸ’¡ Solutions:")
    print("   1. Install required packages:")
    print("      pip install datasets pillow tqdm")
    print("   2. Check internet connection")
    print("   3. Try again (dataset will be cached)")
    sys.exit(1)

# =====================================================
# STEP 2: PROCESS AND SAVE IMAGES
# =====================================================
print("\n" + "=" * 70)
print("STEP 2: PROCESSING IMAGES")
print("=" * 70)

# Progress bar
pbar = tqdm(
    total=total_samples,
    initial=start_idx,
    desc="Processing",
    unit="img",
    ncols=100
)

errors = []
batch_size = 100  # Save progress every N images
skipped = 0

try:
    for idx in range(start_idx, total_samples):
        try:
            sample = dataset[idx]
            
            # Get image
            image = sample['image']
            
            # Validate image
            if image is None or image.size[0] == 0 or image.size[1] == 0:
                skipped += 1
                pbar.update(1)
                continue
            
            # Resize to training size
            if image.size != IMAGE_SIZE:
                image = image.resize(IMAGE_SIZE, Image.LANCZOS)
            
            # Convert to RGB if needed
            if image.mode != 'RGB':
                image = image.convert('RGB')
            
            # Get labels (as integers from HuggingFace)
            race = int(sample['race'])
            gender = int(sample['gender'])
            age = int(sample['age'])
            
            # Validate labels
            if race not in RACE_MAPPING:
                print(f"\nâš ï¸  Invalid race label {race} at idx {idx}")
                skipped += 1
                pbar.update(1)
                continue
            
            # Save image with consistent naming
            image_filename = f"{idx:06d}.jpg"
            image_path = os.path.join(TRAIN_DIR, image_filename)
            image.save(image_path, 'JPEG', quality=IMAGE_QUALITY, optimize=True)
            
            # Store data with string labels for compatibility
            csv_data.append({
                'file': f"train/{image_filename}",
                'race': RACE_MAPPING[race],
                'gender': GENDER_MAPPING[gender],
                'age': AGE_MAPPING[age],
                'race_id': race,
                'gender_id': gender,
                'age_id': age
            })
            
            # Update progress
            pbar.update(1)
            
            # Save progress periodically
            if (idx + 1) % batch_size == 0:
                save_progress(idx + 1, csv_data)
            
        except KeyboardInterrupt:
            raise
        except Exception as e:
            errors.append({'idx': idx, 'error': str(e)})
            pbar.update(1)
            continue

except KeyboardInterrupt:
    print("\n\nâš ï¸  Download interrupted by user")
    print(f"   Progress saved at image {idx + 1:,}")
    print(f"   Run this script again to resume")
    save_progress(idx + 1, csv_data)
    pbar.close()
    sys.exit(0)

pbar.close()

# Final save
save_progress(total_samples, csv_data)

print(f"\nâœ… Successfully processed: {len(csv_data):,} images")
if skipped > 0:
    print(f"âš ï¸  Skipped: {skipped:,} images (invalid)")
if errors:
    print(f"âŒ Errors: {len(errors):,} images (see error log)")

# =====================================================
# STEP 3: CREATE CSV FILE
# =====================================================
print("\n" + "=" * 70)
print("STEP 3: CREATING LABELS CSV")
print("=" * 70)

try:
    df = pd.DataFrame(csv_data)
    
    # Save with string labels (for training pipeline)
    df_string = df[['file', 'race', 'gender', 'age']].copy()
    df_string.to_csv(CSV_OUTPUT, index=False)
    
    print(f"âœ… CSV saved successfully!")
    print(f"   Location: {CSV_OUTPUT}")
    print(f"   Rows: {len(df_string):,}")
    print(f"   Columns: {list(df_string.columns)}")
    
    # Also save with integer labels (for reference)
    csv_int_output = CSV_OUTPUT.replace('.csv', '_with_ids.csv')
    df.to_csv(csv_int_output, index=False)
    print(f"   Integer labels saved: {csv_int_output}")

except Exception as e:
    print(f"âŒ Error saving CSV: {e}")
    sys.exit(1)

# =====================================================
# STEP 4: VERIFICATION & STATISTICS
# =====================================================
print("\n" + "=" * 70)
print("STEP 4: VERIFICATION & STATISTICS")
print("=" * 70)

# Verify files
image_files = [f for f in os.listdir(TRAIN_DIR) if f.endswith('.jpg')]
print(f"\nâœ… Files verification:")
print(f"   Images in folder: {len(image_files):,}")
print(f"   Rows in CSV: {len(df_string):,}")

if len(image_files) == len(df_string):
    print(f"   âœ… Perfect match!")
else:
    diff = abs(len(image_files) - len(df_string))
    print(f"   âš ï¸  Mismatch: {diff} files difference")

# Dataset distribution
print(f"\nðŸ“Š Dataset Distribution:")

print(f"\n   Race:")
race_counts = df_string['race'].value_counts().sort_index()
for race, count in race_counts.items():
    pct = (count / len(df_string)) * 100
    print(f"     {race:20s}: {count:6,} ({pct:5.2f}%)")

print(f"\n   Gender:")
gender_counts = df_string['gender'].value_counts()
for gender, count in gender_counts.items():
    pct = (count / len(df_string)) * 100
    print(f"     {gender:20s}: {count:6,} ({pct:5.2f}%)")

print(f"\n   Age Groups:")
age_counts = df_string['age'].value_counts()
for age, count in list(age_counts.items())[:5]:
    pct = (count / len(df_string)) * 100
    print(f"     {age:20s}: {count:6,} ({pct:5.2f}%)")
if len(age_counts) > 5:
    print(f"     ... and {len(age_counts) - 5} more groups")

# Calculate storage
try:
    total_size = sum(
        os.path.getsize(os.path.join(TRAIN_DIR, f))
        for f in image_files
    )
    size_gb = total_size / (1024**3)
    size_mb = total_size / (1024**2)
    avg_size_kb = (total_size / len(image_files)) / 1024
    
    print(f"\nðŸ’¾ Storage:")
    print(f"     Total: {size_gb:.2f} GB ({size_mb:.0f} MB)")
    print(f"     Average per image: {avg_size_kb:.1f} KB")
except Exception as e:
    print(f"\nâš ï¸  Could not calculate storage: {e}")

# =====================================================
# STEP 5: CLEANUP
# =====================================================
print("\n" + "=" * 70)
print("STEP 5: CLEANUP")
print("=" * 70)

# Remove progress file (download complete)
if os.path.exists(PROGRESS_FILE):
    try:
        os.remove(PROGRESS_FILE)
        print("âœ… Removed progress tracking file")
    except:
        print("âš ï¸  Could not remove progress file")

# Save error log if any
if errors:
    error_file = os.path.join(OUTPUT_DIR, "download_errors.txt")
    try:
        with open(error_file, 'w') as f:
            f.write(f"Total errors: {len(errors)}\n\n")
            for err in errors:
                f.write(f"Image {err['idx']:06d}: {err['error']}\n")
        print(f"âš ï¸  Error log saved: {error_file}")
    except:
        print(f"âš ï¸  Could not save error log")

# =====================================================
# FINAL REPORT
# =====================================================
print("\n" + "=" * 70)
print("âœ… DOWNLOAD COMPLETE!")
print("=" * 70)

print(f"\nðŸ“‚ Dataset Location:")
print(f"   {OUTPUT_DIR}")

print(f"\nðŸ“„ Files Created:")
print(f"   âœ… train_labels.csv ({len(df_string):,} rows)")
print(f"   âœ… train/ folder ({len(image_files):,} images)")
try:
    print(f"   âœ… Total size: {size_gb:.2f} GB")
except:
    pass

print(f"\nðŸŽ¯ Next Steps:")
print(f"   1. cd {OUTPUT_DIR}")
print(f"   2. python newbalance.py     # Balance dataset")
print(f"   3. python data_loader.py    # Test data loading")
print(f"   4. python train.py          # Start training")

print(f"\nðŸ’¡ Tips:")
print(f"   - Dataset is in standard FairFace format")
print(f"   - All labels are string format (compatible with config.py)")
print(f"   - Images resized to {IMAGE_SIZE} for efficiency")
print(f"   - Run newbalance.py to create balanced training set")

print("\n" + "=" * 70)
print("Dataset ready for training! ðŸš€")
print("=" * 70 + "\n")