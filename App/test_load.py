"""
Test script để load models Keras 3
"""
import os
os.environ['KERAS_BACKEND'] = 'tensorflow'

import keras
print(f"Keras version: {keras.__version__}")

from focal_loss import SparseCategoricalFocalLoss
from custom_layers_keras3 import KerasMean, KerasMax, channel_attention_module, spatial_attention_module, cbam_block

# Custom objects
custom_objects = {
    'SparseCategoricalFocalLoss': SparseCategoricalFocalLoss,
    'Mean': KerasMean,
    'Max': KerasMax,
    'channel_attention_module': channel_attention_module,
    'spatial_attention_module': spatial_attention_module,
    'cbam_block': cbam_block
}

# Test load 1 model
model_path = 'models/best_teeth_cbam_focal_v1.h5'

if os.path.exists(model_path):
    print(f"Loading {model_path}...")
    try:
        import tempfile
        import shutil
        
        # Copy to temp
        with tempfile.NamedTemporaryFile(suffix='.h5', delete=False) as tmp:
            temp_path = tmp.name
        
        shutil.copy2(model_path, temp_path)
        
        # Load với custom objects
        with keras.utils.custom_object_scope(custom_objects):
            model = keras.models.load_model(temp_path, compile=False)
        
        # Clean up
        os.unlink(temp_path)
        
        print("✅ Model loaded successfully!")
        print(model.summary())
        
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
else:
    print(f"Model not found: {model_path}")
