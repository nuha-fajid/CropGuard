import tensorflow as tf
import numpy as np
from PIL import Image

# Load SavedModel
model = tf.keras.models.load_model("model/exported_model")

# Get inference function
predict_fn = model.signatures["serving_default"]


def predict_image(image_path):
    # Load image
    img = Image.open(image_path).convert("RGB")

    # Resize
    img = img.resize((224, 224))

    # Convert to numpy
    img = np.array(img)

    # Normalize
    img = img / 255.0

    # Convert dtype (model expects float16)
    img = img.astype(np.float16)

    # Add batch dimension
    img = np.expand_dims(img, axis=0)

    # Predict
    output = predict_fn(input_layer_1=tf.constant(img))

    # Extract predictions
    preds = list(output.values())[0].numpy()

    return preds


# Test run
if __name__ == "__main__":
    result = predict_image("test_leaf.png")
    print(result.shape)