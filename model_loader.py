
# ============================================================
# MODEL LOADER
# Cervical Cell Classification Deployment System
#
# Deployed Main Supervised Model:
# MobileNetV3Small + CBAM
#
# TensorFlow 2.22 / Keras 3 compatible
# ============================================================

import numpy as np
import tensorflow as tf

from pathlib import Path
from PIL import Image


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_DIR = BASE_DIR / "models"

IMAGE_SIZE = (300, 300)

NUM_CLASSES = 5


# ============================================================
# 2. MODEL FILES
# ============================================================

MODEL_FILES = {
    "student_small": "FINAL_MobileNetV3Small_CBAM.keras"
}


# ============================================================
# 3. MODEL DISPLAY NAMES
# ============================================================

MODEL_NAMES = {
    "student_small": "MobileNetV3Small + CBAM (Main Supervised Model)"
}

# The deployed Main Supervised Model is MobileNetV3Small + CBAM.
FINAL_MODEL_KEY = "student_small"


# ============================================================
# 4. CLASS NAMES
# IMPORTANT: Keep the original Notebook class order.
# ============================================================

CLASS_NAMES = [

    "Parabasal",

    "Dyskeratotic",

    "Metaplastic",

    "Superficial-Intermediate",

    "Koilocytotic"

]


CLASS_MAPPING = {

    "im_Parabasal": 0,

    "im_Dyskeratotic": 1,

    "im_Metaplastic": 2,

    "im_Superficial-Intermediate": 3,

    "im_Koilocytotic": 4

}


# ============================================================
# 5. TEACHER CUSTOM CBAM LAYERS
# Package: CervicalCBAM
# ============================================================

@tf.keras.utils.register_keras_serializable(
    package="CervicalCBAM"
)
class ChannelAveragePooling(tf.keras.layers.Layer):

    def call(self, inputs):

        return tf.reduce_mean(
            inputs,
            axis=-1,
            keepdims=True
        )

    def compute_output_shape(self, input_shape):

        return tuple(input_shape[:-1]) + (1,)


@tf.keras.utils.register_keras_serializable(
    package="CervicalCBAM"
)
class ChannelMaximumPooling(tf.keras.layers.Layer):

    def call(self, inputs):

        return tf.reduce_max(
            inputs,
            axis=-1,
            keepdims=True
        )

    def compute_output_shape(self, input_shape):

        return tuple(input_shape[:-1]) + (1,)


# ============================================================
# 6. STUDENT CUSTOM CBAM LAYERS
# Package: CervicalStudent
# ============================================================

@tf.keras.utils.register_keras_serializable(
    package="CervicalStudent"
)
class ChannelAveragePoolingStudent(tf.keras.layers.Layer):

    def call(self, inputs):

        return tf.reduce_mean(
            inputs,
            axis=-1,
            keepdims=True
        )

    def compute_output_shape(self, input_shape):

        return tuple(input_shape[:-1]) + (1,)


@tf.keras.utils.register_keras_serializable(
    package="CervicalStudent"
)
class ChannelMaximumPoolingStudent(tf.keras.layers.Layer):

    def call(self, inputs):

        return tf.reduce_max(
            inputs,
            axis=-1,
            keepdims=True
        )

    def compute_output_shape(self, input_shape):

        return tuple(input_shape[:-1]) + (1,)


# ============================================================
# 7. KERAS 3 COMPATIBILITY LAYERS
# Registered custom layers used by the MobileNetV3Small + CBAM model.
#
# Original operations:
# Add(x, 3.0)
# Multiply(x, 1/6)
#
# These preserve the original mathematical operations.
# ============================================================

@tf.keras.utils.register_keras_serializable(
    package="CervicalCompatibility"
)
class AddScalar3(tf.keras.layers.Layer):

    def call(self, inputs):

        return inputs + tf.cast(
            3.0,
            inputs.dtype
        )


@tf.keras.utils.register_keras_serializable(
    package="CervicalCompatibility"
)
class MultiplyScalarSixth(tf.keras.layers.Layer):

    def call(self, inputs):

        return inputs * tf.cast(
            1.0 / 6.0,
            inputs.dtype
        )


# ============================================================
# 8. CUSTOM OBJECT REGISTRY
# ============================================================

CUSTOM_OBJECTS = {

    # Teacher CBAM

    "ChannelAveragePooling":
        ChannelAveragePooling,

    "ChannelMaximumPooling":
        ChannelMaximumPooling,

    "CervicalCBAM>ChannelAveragePooling":
        ChannelAveragePooling,

    "CervicalCBAM>ChannelMaximumPooling":
        ChannelMaximumPooling,


    # Student CBAM

    "ChannelAveragePoolingStudent":
        ChannelAveragePoolingStudent,

    "ChannelMaximumPoolingStudent":
        ChannelMaximumPoolingStudent,

    "CervicalStudent>ChannelAveragePoolingStudent":
        ChannelAveragePoolingStudent,

    "CervicalStudent>ChannelMaximumPoolingStudent":
        ChannelMaximumPoolingStudent,


    # MobileNetV3Small Keras 3 compatibility

    "AddScalar3":
        AddScalar3,

    "CervicalCompatibility>AddScalar3":
        AddScalar3,

    "MultiplyScalarSixth":
        MultiplyScalarSixth,

    "CervicalCompatibility>MultiplyScalarSixth":
        MultiplyScalarSixth

}


# ============================================================
# 9. AVAILABLE MODEL CHECK
# ============================================================

def get_available_models():

    available = {}

    for key, filename in MODEL_FILES.items():

        model_path = MODEL_DIR / filename

        available[key] = {

            "name": MODEL_NAMES[key],

            "file": filename,

            "exists": model_path.is_file()

        }

    return available


# ============================================================
# 10. MODEL LOADING FUNCTION
# ============================================================

def load_model(model_key):

    if model_key not in MODEL_FILES:

        raise ValueError(
            f"Unknown model: {model_key}. "
            f"Available models: {list(MODEL_FILES.keys())}"
        )


    model_path = MODEL_DIR / MODEL_FILES[model_key]


    if not model_path.is_file():

        raise FileNotFoundError(
            f"Model file not found:\n{model_path}"
        )


    print("\n" + "=" * 60)

    print("LOADING MODEL")

    print("Model:", MODEL_NAMES[model_key])

    print("File:", model_path.name)

    print("=" * 60)


    # Load model with custom CBAM layers.

    model = tf.keras.models.load_model(

        str(model_path),

        custom_objects=CUSTOM_OBJECTS,

        compile=False,

        safe_mode=True

    )


    # --------------------------------------------------------
    # INPUT VALIDATION
    # --------------------------------------------------------

    if isinstance(model.input_shape, list):

        raise ValueError(
            "Multiple model inputs are not supported."
        )


    if tuple(model.input_shape[1:]) != (300, 300, 3):

        raise ValueError(
            f"Unexpected input shape: {model.input_shape}"
        )


    # --------------------------------------------------------
    # OUTPUT VALIDATION
    # --------------------------------------------------------

    if isinstance(model.output_shape, list):

        raise ValueError(
            "Multiple model outputs are not supported."
        )


    if model.output_shape[-1] != NUM_CLASSES:

        raise ValueError(
            f"Expected 5 output classes, "
            f"got {model.output_shape}"
        )


    # Freeze model for inference.

    model.trainable = False


    # --------------------------------------------------------
    # MODEL INFORMATION
    # --------------------------------------------------------

    print("\nMODEL LOADED SUCCESSFULLY")

    print("Name:", model.name)

    print("Input:", model.input_shape)

    print("Output:", model.output_shape)

    print(
        "Parameters:",
        f"{model.count_params():,}"
    )

    print("Trainable:", model.trainable)

    print("=" * 60)


    return model


# ============================================================
# 11. IMAGE PREPROCESSING
#
# Notebook pipeline:
# RGB image -> Resize 300x300 -> Float32
# Pixel range: 0-255
#
# IMPORTANT:
# Do not externally normalize to 0-1.
# MobileNetV3 internal preprocessing is enabled.
# Teacher preprocessing is inside its model graph.
# ============================================================


def preprocess_image(image):

    # Handle PIL images
    if isinstance(image, Image.Image):
        image = image.convert("RGB")
        image_array = np.asarray(image)

    # Handle TensorFlow tensors
    elif tf.is_tensor(image):
        image_array = image.numpy()

    # Handle NumPy arrays
    else:
        image_array = np.asarray(image)

    # Grayscale -> RGB
    if image_array.ndim == 2:
        image_array = np.stack(
            [image_array] * 3,
            axis=-1
        )

    # Single channel -> RGB
    elif image_array.ndim == 3 and image_array.shape[-1] == 1:
        image_array = np.repeat(
            image_array,
            3,
            axis=-1
        )

    # RGBA -> RGB
    elif image_array.ndim == 3 and image_array.shape[-1] == 4:
        image_array = image_array[:, :, :3]

    # Validate dimensions
    if image_array.ndim != 3 or image_array.shape[-1] != 3:
        raise ValueError(
            "Input image must be a valid RGB image."
        )

    # Convert to float32
    image_array = image_array.astype(np.float32)

    if not np.isfinite(image_array).all():
        raise ValueError(
            "Image contains invalid pixel values."
        )

    # Handle normalized 0-1 arrays
    if image_array.min() >= 0 and image_array.max() <= 1.0:
        image_array = image_array * 255.0

    # Validate pixel range
    if image_array.min() < 0 or image_array.max() > 255:
        raise ValueError(
            "Image pixel values must be between 0 and 255."
        )

    # Convert to tensor
    image_tensor = tf.convert_to_tensor(
        image_array,
        dtype=tf.float32
    )

    # Resize only when necessary
    if tuple(image_array.shape[:2]) != IMAGE_SIZE:
        image_tensor = tf.image.resize(
            image_tensor,
            IMAGE_SIZE,
            method="bilinear"
        )

    # Add batch dimension
    image_tensor = tf.expand_dims(
        image_tensor,
        axis=0
    )

    return image_tensor



# ============================================================
# 12. IMAGE PREDICTION
# ============================================================

def predict_image(model, image):

    # Preprocess.

    processed_image = preprocess_image(
        image
    )


    # Run inference.

    output = model(

        processed_image,

        training=False

    )


    probabilities = np.asarray(
        output
    )[0]


    # Validate output.

    if probabilities.shape != (NUM_CLASSES,):

        raise ValueError(
            "Unexpected prediction output shape."
        )


    if not np.isfinite(probabilities).all():

        raise ValueError(
            "Prediction contains invalid values."
        )

    # The verified final checkpoint ends with a 5-unit softmax layer.
    # Check that the returned values are valid class probabilities.
    if np.any(probabilities < -1e-6) or np.any(probabilities > 1.000001):

        raise ValueError(
            "Model output is outside the expected probability range [0, 1]."
        )

    if not np.isclose(
        float(np.sum(probabilities)),
        1.0,
        rtol=1e-3,
        atol=1e-3
    ):

        raise ValueError(
            "Model output does not sum to approximately 1.0; "
            "check the model output activation and preprocessing."
        )


    # Predicted class.

    predicted_index = int(
        np.argmax(probabilities)
    )


    predicted_class = CLASS_NAMES[
        predicted_index
    ]


    confidence = float(
        probabilities[predicted_index]
    )


    # All class probabilities.

    class_probabilities = {

        CLASS_NAMES[i]: float(
            probabilities[i]
        )

        for i in range(NUM_CLASSES)

    }


    return {

        "predicted_class": predicted_class,

        "predicted_index": predicted_index,

        "confidence": confidence,

        "confidence_percent": confidence * 100,

        "probabilities": class_probabilities

    }




# ============================================================
# 13. NOTEBOOK-ALIGNED GRAD-CAM UTILITIES
# MobileNetV3Small + CBAM
#
# Follows Notebook Step 10:
# - Select the final spatial feature map after CBAM.
# - Compute Grad-CAM for the predicted class.
# - Display the CBAM spatial-attention map separately.
# ============================================================

def build_gradcam_models(model):
    """
    Build Grad-CAM and CBAM spatial-attention models using the
    automatic layer-selection procedure used in Notebook Step 10.
    """
    spatial_candidates = []

    for layer in model.layers:
        try:
            shape = tuple(layer.output.shape)
            if (
                len(shape) == 4
                and shape[1] is not None
                and shape[2] is not None
                and shape[1] > 1
                and shape[2] > 1
                and shape[3] is not None
                and shape[3] > 1
            ):
                spatial_candidates.append(layer)
        except (AttributeError, TypeError, ValueError):
            continue

    if not spatial_candidates:
        raise ValueError(
            "No spatial feature layer was found for MobileNetV3Small Grad-CAM."
        )

    target_layer = spatial_candidates[-1]

    grad_model = tf.keras.Model(
        inputs=model.inputs,
        outputs=[target_layer.output, model.output],
        name="MobileNetV3Small_GradCAM"
    )

    attention_candidates = [
        layer for layer in model.layers
        if "mobilenetv3small_spatial_attention" in layer.name.lower()
    ]

    attention_model = None
    attention_layer_name = None

    if attention_candidates:
        attention_layer = attention_candidates[-1]
        attention_layer_name = attention_layer.name
        attention_model = tf.keras.Model(
            inputs=model.inputs,
            outputs=attention_layer.output,
            name="CBAM_Spatial_Attention"
        )

    return {
        "gradcam": grad_model,
        "attention": attention_model,
        "target_layer_name": target_layer.name,
        "attention_layer_name": attention_layer_name
    }


def compute_gradcam(grad_model, image_batch, class_index):
    """
    Compute Grad-CAM for one image and one class using the final
    spatial feature map selected by the Notebook's Step 10 procedure.
    """
    if not tf.is_tensor(image_batch):
        image_batch = tf.convert_to_tensor(
            image_batch,
            dtype=tf.float32
        )

    if len(image_batch.shape) != 4 or image_batch.shape[0] != 1:
        raise ValueError(
            "Grad-CAM expects one preprocessed image with shape "
            "(1, 300, 300, 3)."
        )

    if not isinstance(class_index, (int, np.integer)):
        raise TypeError("class_index must be an integer.")

    if not 0 <= int(class_index) < NUM_CLASSES:
        raise ValueError(
            f"class_index must be between 0 and {NUM_CLASSES - 1}."
        )

    with tf.GradientTape() as tape:
        feature_maps, predictions = grad_model(
            image_batch,
            training=False
        )
        class_score = predictions[:, int(class_index)]

    gradients = tape.gradient(class_score, feature_maps)

    if gradients is None:
        raise RuntimeError(
            "Grad-CAM gradients are unavailable for the selected feature layer."
        )

    weights = tf.reduce_mean(
        gradients,
        axis=(1, 2),
        keepdims=True
    )

    cam = tf.reduce_sum(
        weights * feature_maps,
        axis=-1
    )

    cam = tf.nn.relu(cam)[0]
    cam = tf.image.resize(
        cam[..., tf.newaxis],
        IMAGE_SIZE
    )
    cam = tf.squeeze(cam, axis=-1)

    cam_max = tf.reduce_max(cam)
    cam = cam / (cam_max + 1e-8)

    return np.clip(cam.numpy(), 0.0, 1.0)


# ============================================================
# 14. MODEL INFORMATION
# ============================================================

def get_model_info(model, model_key):

    model_path = MODEL_DIR / MODEL_FILES[model_key]


    return {

        "model_key": model_key,

        "model_name": MODEL_NAMES[model_key],

        "architecture": model.name,

        "input_shape": model.input_shape,

        "output_shape": model.output_shape,

        "parameters": model.count_params(),

        "file_size_mb": round(
            model_path.stat().st_size / (1024 * 1024),
            2
        ),

        "classes": CLASS_NAMES

    }


# ============================================================
# 15. STANDALONE TEST
# ============================================================

if __name__ == "__main__":

    print("\nCERVICAL CELL MODEL LOADER")

    print("TensorFlow:", tf.__version__)

    print("Model directory:", MODEL_DIR)


    print("\nAVAILABLE MODELS")

    for key, info in get_available_models().items():

        print(
            key,
            "->",
            info["exists"]
        )


    print("\nMODEL LOADER INITIALIZED")

    print("Input size:", IMAGE_SIZE)

    print("Number of classes:", NUM_CLASSES)

    print("Class names:", CLASS_NAMES)

    print("\nREADY FOR DEPLOYMENT")

# ============================================================
# END OF MODEL LOADER
# ============================================================
