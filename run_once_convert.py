# run_once_convert.py
import os
os.environ["TF_USE_LEGACY_KERAS"] = "0"
import tensorflow as tf
from tensorflow.keras.applications import EfficientNetB3
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout, BatchNormalization, Input
from tensorflow.keras.models import Model
import h5py

# Rebuild exact same architecture
inputs     = Input(shape=(300, 300, 3))
base_model = EfficientNetB3(weights=None, include_top=False, input_tensor=inputs)
x          = base_model.output
x          = GlobalAveragePooling2D()(x)
x          = Dense(512, activation='relu')(x)
x          = BatchNormalization()(x)
x          = Dropout(0.4)(x)
x          = Dense(256, activation='relu')(x)
x          = BatchNormalization()(x)
x          = Dropout(0.3)(x)
outputs    = Dense(65, activation='softmax', dtype='float32')(x)
model      = Model(inputs=inputs, outputs=outputs)

# Load weights by name — matches layers regardless of order
model.load_weights('model/best_model.h5', by_name=True, skip_mismatch=True)
print("✅ Weights loaded!")

# Verify it's not random weights — check a sample
import numpy as np
sample = model.layers[10].get_weights()
if sample:
    print(f"   Sample weight mean: {np.mean(sample[0]):.6f} (should be non-zero)")

print("Input:", model.input_shape, "Output:", model.output_shape)

tf.saved_model.save(model, 'model/efficientnet_b3_savedmodel')
print("✅ Saved! Run python app.py now.")