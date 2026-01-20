"""
CNN Model Architecture for FairFace Multi-Task Classification
Predicts: Race, Gender, and Age Group
"""

import tensorflow as tf
from tensorflow.keras import layers, models, regularizers
from tensorflow.keras.applications import ResNet50, MobileNetV2, EfficientNetB0
import logging

import config

logger = logging.getLogger(__name__)


class FairFaceCNN:
    """
    Multi-task CNN model for race, gender, and age classification
    """
    
    def __init__(self, use_pretrained=False, base_model_name='resnet50'):
        """
        Initialize model
        
        Args:
            use_pretrained: Use pretrained weights (transfer learning)
            base_model_name: Base model for transfer learning
        """
        self.use_pretrained = use_pretrained
        self.base_model_name = base_model_name
        self.model = None
    
    def build_custom_cnn(self, input_shape):
        """
        Build custom CNN from scratch
        
        Args:
            input_shape: Input image shape
            
        Returns:
            Keras model
        """
        logger.info("Building custom CNN architecture...")
        
        inputs = layers.Input(shape=input_shape, name='input_image')
        
        x = inputs
        
        # Convolutional blocks
        for i, conv_config in enumerate(config.CONV_LAYERS):
            # Convolutional layer
            x = layers.Conv2D(
                filters=conv_config['filters'],
                kernel_size=conv_config['kernel_size'],
                activation=conv_config['activation'],
                padding='same',
                kernel_regularizer=regularizers.l2(0.0001),
                name=f'conv_{i+1}'
            )(x)
            
            # Batch normalization
            if config.USE_BATCH_NORM:
                x = layers.BatchNormalization(name=f'bn_{i+1}')(x)
            
            # Max pooling
            x = layers.MaxPooling2D(
                pool_size=config.POOL_SIZE,
                name=f'pool_{i+1}'
            )(x)
            
            # Spatial dropout for regularization
            if config.SPATIAL_DROPOUT_RATE > 0:
                x = layers.SpatialDropout2D(
                    config.SPATIAL_DROPOUT_RATE,
                    name=f'spatial_dropout_{i+1}'
                )(x)
        
        # Global pooling or flatten
        if config.USE_GLOBAL_AVERAGE_POOLING:
            x = layers.GlobalAveragePooling2D(name='global_avg_pool')(x)
        else:
            x = layers.Flatten(name='flatten')(x)
        
        # Dense layers
        for i, units in enumerate(config.DENSE_LAYERS):
            x = layers.Dense(
                units,
                activation='relu',
                kernel_regularizer=regularizers.l2(0.0001),
                name=f'dense_{i+1}'
            )(x)
            
            if config.USE_BATCH_NORM:
                x = layers.BatchNormalization(name=f'dense_bn_{i+1}')(x)
            
            x = layers.Dropout(config.DROPOUT_RATE, name=f'dropout_{i+1}')(x)
        
        # Output heads
        race_output = layers.Dense(
            config.NUM_RACES,
            activation='softmax',
            name='race_output'
        )(x)
        
        gender_output = layers.Dense(
            config.NUM_GENDERS,
            activation='softmax',
            name='gender_output'
        )(x)
        
        age_output = layers.Dense(
            config.NUM_AGE_GROUPS,
            activation='softmax',
            name='age_output'
        )(x)
        
        # Create model
        model = models.Model(
            inputs=inputs,
            outputs=[race_output, gender_output, age_output],
            name='fairface_cnn'
        )
        
        return model
    
    def build_transfer_learning_model(self, input_shape):
        """
        Build model using transfer learning
        
        Args:
            input_shape: Input image shape
            
        Returns:
            Keras model
        """
        logger.info(f"Building transfer learning model with {self.base_model_name}...")
        
        inputs = layers.Input(shape=input_shape, name='input_image')
        
        # Load base model
        if self.base_model_name.lower() == 'resnet50':
            base_model = ResNet50(
                include_top=False,
                weights='imagenet',
                input_tensor=inputs
            )
        elif self.base_model_name.lower() == 'mobilenetv2':
            base_model = MobileNetV2(
                include_top=False,
                weights='imagenet',
                input_tensor=inputs
            )
        elif self.base_model_name.lower() == 'efficientnetb0':
            base_model = EfficientNetB0(
                include_top=False,
                weights='imagenet',
                input_tensor=inputs
            )
        else:
            raise ValueError(f"Unknown base model: {self.base_model_name}")
        
        # Freeze base model layers (optional - can be unfrozen for fine-tuning)
        base_model.trainable = False
        
        # Get base model output
        x = base_model.output
        
        # Global pooling
        x = layers.GlobalAveragePooling2D(name='global_avg_pool')(x)
        
        # Dense layers
        for i, units in enumerate(config.DENSE_LAYERS):
            x = layers.Dense(
                units,
                activation='relu',
                kernel_regularizer=regularizers.l2(0.0001),
                name=f'dense_{i+1}'
            )(x)
            
            if config.USE_BATCH_NORM:
                x = layers.BatchNormalization(name=f'dense_bn_{i+1}')(x)
            
            x = layers.Dropout(config.DROPOUT_RATE, name=f'dropout_{i+1}')(x)
        
        # Output heads
        race_output = layers.Dense(
            config.NUM_RACES,
            activation='softmax',
            name='race_output'
        )(x)
        
        gender_output = layers.Dense(
            config.NUM_GENDERS,
            activation='softmax',
            name='gender_output'
        )(x)
        
        age_output = layers.Dense(
            config.NUM_AGE_GROUPS,
            activation='softmax',
            name='age_output'
        )(x)
        
        # Create model
        model = models.Model(
            inputs=inputs,
            outputs=[race_output, gender_output, age_output],
            name=f'fairface_{self.base_model_name}'
        )
        
        return model
    
    def build(self):
        """
        Build model based on configuration
        
        Returns:
            Compiled Keras model
        """
        input_shape = (config.IMG_HEIGHT, config.IMG_WIDTH, config.IMG_CHANNELS)
        
        if self.use_pretrained:
            self.model = self.build_transfer_learning_model(input_shape)
        else:
            self.model = self.build_custom_cnn(input_shape)
        
        logger.info("Model built successfully")
        
        return self.model
    
    def compile_model(self, learning_rate=None):
        """
        Compile model with losses and optimizer
        
        Args:
            learning_rate: Initial learning rate
        """
        if self.model is None:
            raise ValueError("Model not built yet. Call build() first.")
        
        learning_rate = learning_rate or config.INITIAL_LEARNING_RATE
        
        # Define optimizer
        if config.OPTIMIZER.lower() == 'adam':
            optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
        elif config.OPTIMIZER.lower() == 'sgd':
            optimizer = tf.keras.optimizers.SGD(
                learning_rate=learning_rate,
                momentum=config.MOMENTUM
            )
        elif config.OPTIMIZER.lower() == 'rmsprop':
            optimizer = tf.keras.optimizers.RMSprop(learning_rate=learning_rate)
        else:
            raise ValueError(f"Unknown optimizer: {config.OPTIMIZER}")
        
        # Define losses
        losses = {
            'race_output': 'categorical_crossentropy',
            'gender_output': 'categorical_crossentropy',
            'age_output': 'categorical_crossentropy'
        }
        
        # Define metrics
        metrics = {
            'race_output': ['accuracy'],
            'gender_output': ['accuracy'],
            'age_output': ['accuracy']
        }
        
        # Compile
        self.model.compile(
            optimizer=optimizer,
            loss=losses,
            loss_weights=config.LOSS_WEIGHTS,
            metrics=metrics
        )
        
        logger.info(f"Model compiled with {config.OPTIMIZER} optimizer")
        logger.info(f"Learning rate: {learning_rate}")
        
        return self.model
    
    def summary(self):
        """Print model summary"""
        if self.model is None:
            raise ValueError("Model not built yet. Call build() first.")
        
        self.model.summary()
    
    def get_model(self):
        """Get the built model"""
        return self.model
    
    def save_model(self, filepath=None):
        """
        Save model to file
        
        Args:
            filepath: Path to save model
        """
        if self.model is None:
            raise ValueError("Model not built yet. Call build() first.")
        
        filepath = filepath or config.get_model_path()
        self.model.save(filepath)
        logger.info(f"Model saved to {filepath}")
    
    def load_model(self, filepath=None):
        """
        Load model from file
        
        Args:
            filepath: Path to model file
        """
        filepath = filepath or config.get_model_path()
        self.model = models.load_model(filepath)
        logger.info(f"Model loaded from {filepath}")
        return self.model


def create_model(use_pretrained=False, base_model_name='resnet50'):
    """
    Create and compile FairFace CNN model
    
    Args:
        use_pretrained: Use pretrained weights
        base_model_name: Base model for transfer learning
        
    Returns:
        Compiled Keras model
    """
    logger.info("=" * 60)
    logger.info("CREATING FAIRFACE CNN MODEL")
    logger.info("=" * 60)
    
    # Create model
    model_builder = FairFaceCNN(
        use_pretrained=use_pretrained,
        base_model_name=base_model_name
    )
    
    # Build and compile
    model = model_builder.build()
    model = model_builder.compile_model()
    
    # Print summary
    logger.info("\nModel Summary:")
    model_builder.summary()
    
    # Count parameters
    total_params = model.count_params()
    logger.info(f"\nTotal parameters: {total_params:,}")
    
    logger.info("=" * 60)
    logger.info("MODEL CREATION COMPLETE")
    logger.info("=" * 60)
    
    return model, model_builder


if __name__ == "__main__":
    # Test model creation
    logger.info("Testing model architecture...")
    
    # Create custom CNN
    model, model_builder = create_model(use_pretrained=False)
    
    # Test with dummy input
    import numpy as np
    dummy_input = np.random.rand(1, config.IMG_HEIGHT, config.IMG_WIDTH, config.IMG_CHANNELS)
    predictions = model.predict(dummy_input)
    
    logger.info("\nPrediction shapes:")
    logger.info(f"Race: {predictions[0].shape}")
    logger.info(f"Gender: {predictions[1].shape}")
    logger.info(f"Age: {predictions[2].shape}")
    
    logger.info("\nModel test successful!")