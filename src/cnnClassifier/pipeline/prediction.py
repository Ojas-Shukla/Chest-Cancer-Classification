from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image
from tensorflow.keras.models import load_model


CLASS_NAMES = (
    "Adenocarcinoma",
    "Large Cell Carcinoma",
    "Normal",
    "Squamous Cell Carcinoma",
)
IMAGE_SIZE = (224, 224)

class PredictionPipeline:
    def __init__(self, filename=None, model_path=None):
        self.filename = filename
        self.model_path = Path(model_path) if model_path else (
            Path(__file__).resolve().parents[3] / "artifacts" / "training" / "model.h5",
            Path(__file__).resolve().parents[3] / "model" / "model.h5"
        )
        self.model = load_model(self.model_path, compile=False)

        if self.model.output_shape[-1] != len(CLASS_NAMES):
            raise ValueError(
                f"Expected a {len(CLASS_NAMES)}-class model, "
                f"got output shape {self.model.output_shape}."
            )

    def predict(self, filename=None):
        image_source = filename if filename is not None else self.filename
        if image_source is None:
            raise ValueError("Provide an image path or image file to predict.")

        with Image.open(image_source) as uploaded_image:
            resized_image = uploaded_image.convert("RGB").resize(
                IMAGE_SIZE, Image.Resampling.BILINEAR
            )
            image_array = np.array(resized_image, dtype=np.float32)

        batch = np.expand_dims(image_array, axis=0)
        batch = tf.keras.applications.vgg16.preprocess_input(batch)
        probabilities = self.model.predict(batch, verbose=0)[0]

        if probabilities.shape[0] != len(CLASS_NAMES):
            raise ValueError(
                f"Expected {len(CLASS_NAMES)} prediction scores, "
                f"got {probabilities.shape[0]}."
            )

        ranked_predictions = sorted(
            (
                {"class_name": name, "probability": float(probability)}
                for name, probability in zip(CLASS_NAMES, probabilities)
            ),
            key=lambda item: item["probability"],
            reverse=True,
        )
        return {
            "class_name": ranked_predictions[0]["class_name"],
            "confidence": ranked_predictions[0]["probability"],
            "probabilities": ranked_predictions,
        }