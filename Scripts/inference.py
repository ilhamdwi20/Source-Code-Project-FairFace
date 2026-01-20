"""
Inference Script for FairFace CNN Model
Make predictions on new images
"""

import os
import numpy as np
import cv2
import tensorflow as tf
import logging
from pathlib import Path

import config
from data_loader import preprocess_image_for_inference

# Setup logging
logging.basicConfig(
    level=getattr(logging, config.LOG_LEVEL),
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class FairFacePredictor:
    """
    Predictor class for FairFace model inference
    """
    
    def __init__(self, model_path=None):
        """
        Initialize predictor
        
        Args:
            model_path: Path to trained model
        """
        self.model_path = model_path or config.get_model_path()
        self.model = None
        self.load_model()
    
    def load_model(self):
        """Load trained model"""
        logger.info(f"Loading model from {self.model_path}")
        
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"Model not found: {self.model_path}")
        
        self.model = tf.keras.models.load_model(self.model_path)
        logger.info("Model loaded successfully")
    
    def preprocess_image(self, image_path):
        """
        Preprocess image for inference
        
        Args:
            image_path: Path to image file
            
        Returns:
            Preprocessed image
        """
        img = preprocess_image_for_inference(image_path)
        return img
    
    def predict_single(self, image_path, return_confidence=True):
        """
        Make prediction on single image
        
        Args:
            image_path: Path to image file
            return_confidence: Return confidence scores
            
        Returns:
            Predictions dictionary
        """
        # Preprocess image
        img = self.preprocess_image(image_path)
        
        # Make prediction
        predictions = self.model.predict(img, verbose=0)
        
        # Get predicted classes
        race_pred = np.argmax(predictions[0][0])
        gender_pred = np.argmax(predictions[1][0])
        age_pred = np.argmax(predictions[2][0])
        
        # Get confidence scores
        race_conf = float(np.max(predictions[0][0]))
        gender_conf = float(np.max(predictions[1][0]))
        age_conf = float(np.max(predictions[2][0]))
        
        # Convert to labels
        result = {
            'race': config.IDX_TO_RACE[race_pred],
            'gender': config.IDX_TO_GENDER[gender_pred],
            'age': config.IDX_TO_AGE[age_pred]
        }
        
        if return_confidence:
            result['race_confidence'] = race_conf
            result['gender_confidence'] = gender_conf
            result['age_confidence'] = age_conf
            result['race_probabilities'] = {
                config.IDX_TO_RACE[i]: float(predictions[0][0][i])
                for i in range(len(config.RACES))
            }
            result['gender_probabilities'] = {
                config.IDX_TO_GENDER[i]: float(predictions[1][0][i])
                for i in range(len(config.GENDERS))
            }
            result['age_probabilities'] = {
                config.IDX_TO_AGE[i]: float(predictions[2][0][i])
                for i in range(len(config.AGE_GROUPS))
            }
        
        return result
    
    def predict_batch(self, image_paths, batch_size=None):
        """
        Make predictions on batch of images
        
        Args:
            image_paths: List of image paths
            batch_size: Batch size for inference
            
        Returns:
            List of predictions
        """
        batch_size = batch_size or config.INFERENCE_BATCH_SIZE
        
        logger.info(f"Processing {len(image_paths)} images...")
        
        results = []
        
        for i in range(0, len(image_paths), batch_size):
            batch_paths = image_paths[i:i+batch_size]
            
            # Preprocess batch
            batch_images = []
            valid_paths = []
            
            for path in batch_paths:
                try:
                    img = self.preprocess_image(path)
                    batch_images.append(img[0])  # Remove batch dimension
                    valid_paths.append(path)
                except Exception as e:
                    logger.warning(f"Failed to process {path}: {e}")
                    continue
            
            if not batch_images:
                continue
            
            batch_images = np.array(batch_images)
            
            # Make predictions
            predictions = self.model.predict(batch_images, verbose=0)
            
            # Process predictions
            for j, path in enumerate(valid_paths):
                race_pred = np.argmax(predictions[0][j])
                gender_pred = np.argmax(predictions[1][j])
                age_pred = np.argmax(predictions[2][j])
                
                result = {
                    'image_path': path,
                    'race': config.IDX_TO_RACE[race_pred],
                    'gender': config.IDX_TO_GENDER[gender_pred],
                    'age': config.IDX_TO_AGE[age_pred],
                    'race_confidence': float(np.max(predictions[0][j])),
                    'gender_confidence': float(np.max(predictions[1][j])),
                    'age_confidence': float(np.max(predictions[2][j]))
                }
                
                results.append(result)
            
            logger.info(f"Processed {i+len(batch_paths)}/{len(image_paths)} images")
        
        return results
    
    def predict_directory(self, directory_path, extensions=None):
        """
        Make predictions on all images in directory
        
        Args:
            directory_path: Path to directory
            extensions: List of image extensions to process
            
        Returns:
            List of predictions
        """
        if extensions is None:
            extensions = ['.jpg', '.jpeg', '.png', '.bmp']
        
        # Get all image paths
        image_paths = []
        for ext in extensions:
            image_paths.extend(Path(directory_path).rglob(f'*{ext}'))
        
        image_paths = [str(p) for p in image_paths]
        
        logger.info(f"Found {len(image_paths)} images in {directory_path}")
        
        # Make predictions
        results = self.predict_batch(image_paths)
        
        return results
    
    def predict_and_visualize(self, image_path, save_path=None):
        """
        Make prediction and visualize result
        
        Args:
            image_path: Path to image
            save_path: Path to save visualization
        """
        import matplotlib.pyplot as plt
        
        # Make prediction
        result = self.predict_single(image_path)
        
        # Load and display image
        img = cv2.imread(image_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Create visualization
        fig, ax = plt.subplots(figsize=(10, 8))
        ax.imshow(img)
        ax.axis('off')
        
        # Add predictions as text
        text = f"""
Race: {result['race']} ({result['race_confidence']*100:.1f}%)
Gender: {result['gender']} ({result['gender_confidence']*100:.1f}%)
Age: {result['age']} ({result['age_confidence']*100:.1f}%)
        """
        
        ax.text(
            10, 30,
            text.strip(),
            fontsize=12,
            color='white',
            bbox=dict(boxstyle='round', facecolor='black', alpha=0.7)
        )
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            logger.info(f"Visualization saved to {save_path}")
        
        plt.show()
        plt.close()
        
        return result


def predict_image(image_path, model_path=None):
    """
    Convenience function to predict single image
    
    Args:
        image_path: Path to image
        model_path: Path to model (optional)
        
    Returns:
        Prediction result
    """
    predictor = FairFacePredictor(model_path=model_path)
    result = predictor.predict_single(image_path)
    
    logger.info("\nPrediction Results:")
    logger.info(f"Race: {result['race']} (confidence: {result['race_confidence']*100:.2f}%)")
    logger.info(f"Gender: {result['gender']} (confidence: {result['gender_confidence']*100:.2f}%)")
    logger.info(f"Age: {result['age']} (confidence: {result['age_confidence']*100:.2f}%)")
    
    return result


def predict_directory(directory_path, model_path=None, save_csv=True):
    """
    Convenience function to predict all images in directory
    
    Args:
        directory_path: Path to directory
        model_path: Path to model (optional)
        save_csv: Save results to CSV
        
    Returns:
        List of predictions
    """
    predictor = FairFacePredictor(model_path=model_path)
    results = predictor.predict_directory(directory_path)
    
    if save_csv and results:
        import pandas as pd
        
        df = pd.DataFrame(results)
        csv_path = os.path.join(config.OUTPUTS_DIR, 'inference_results.csv')
        df.to_csv(csv_path, index=False)
        logger.info(f"Results saved to {csv_path}")
    
    return results


def main():
    """
    Main inference script for demonstration
    """
    import argparse
    
    parser = argparse.ArgumentParser(description='FairFace CNN Inference')
    parser.add_argument('--image', type=str, help='Path to single image')
    parser.add_argument('--directory', type=str, help='Path to directory with images')
    parser.add_argument('--model', type=str, default=None, help='Path to model file')
    parser.add_argument('--visualize', action='store_true', help='Visualize prediction')
    parser.add_argument('--output', type=str, default=None, help='Output path for visualization')
    
    args = parser.parse_args()
    
    # Create predictor
    predictor = FairFacePredictor(model_path=args.model)
    
    if args.image:
        # Single image prediction
        if args.visualize:
            result = predictor.predict_and_visualize(args.image, save_path=args.output)
        else:
            result = predictor.predict_single(args.image)
            
        logger.info("\nPrediction Results:")
        logger.info(f"Race: {result['race']} ({result['race_confidence']*100:.1f}%)")
        logger.info(f"Gender: {result['gender']} ({result['gender_confidence']*100:.1f}%)")
        logger.info(f"Age: {result['age']} ({result['age_confidence']*100:.1f}%)")
        
    elif args.directory:
        # Directory prediction
        results = predictor.predict_directory(args.directory)
        
        # Save results
        import pandas as pd
        df = pd.DataFrame(results)
        csv_path = os.path.join(config.OUTPUTS_DIR, 'inference_results.csv')
        df.to_csv(csv_path, index=False)
        
        logger.info(f"\nProcessed {len(results)} images")
        logger.info(f"Results saved to {csv_path}")
        
    else:
        logger.error("Please provide either --image or --directory argument")


if __name__ == "__main__":
    main()