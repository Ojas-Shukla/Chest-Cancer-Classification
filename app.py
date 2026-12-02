import base64
from io import BytesIO
from pathlib import Path

from flask import Flask, render_template, request
from PIL import UnidentifiedImageError
from werkzeug.exceptions import RequestEntityTooLarge

from cnnClassifier.pipeline.prediction import PredictionPipeline


ROOT_DIR = Path(__file__).resolve().parent
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png"}

app = Flask(__name__, template_folder=str(ROOT_DIR / "templates"))
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

predictor = PredictionPipeline(
    model_path=ROOT_DIR / "artifacts" / "training" / "model.h5"
)


@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    error = None
    preview = None

    if request.method == "POST":
        uploaded_file = request.files.get("image")
        if uploaded_file is None or not uploaded_file.filename:
            error = "Choose an image to upload."
        elif Path(uploaded_file.filename).suffix.lower() not in ALLOWED_EXTENSIONS:
            error = "Upload a PNG or JPEG image."
        else:
            image_bytes = uploaded_file.read()
            if not image_bytes:
                error = "The selected file is empty."
            else:
                try:
                    result = predictor.predict(BytesIO(image_bytes))
                except (UnidentifiedImageError, OSError):
                    error = "That file could not be opened as an image. Try a PNG or JPEG."
                else:
                    extension = Path(uploaded_file.filename).suffix.lower()
                    mime_type = "image/png" if extension == ".png" else "image/jpeg"
                    encoded_image = base64.b64encode(image_bytes).decode("ascii")
                    preview = f"data:{mime_type};base64,{encoded_image}"

    return render_template("index.html", result=result, error=error, preview=preview)


@app.errorhandler(RequestEntityTooLarge)
def handle_large_upload(_error):
    return render_template(
        "index.html",
        result=None,
        error="The image is too large. Please upload an image smaller than 10 MB.",
        preview=None,
    ), 413


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5001)