# ---------------------------
# Brain Tumor Detection (HF Space) - Random Forest only
# Matches your VS Code behavior by using the saved preprocessor (.pkl)
# and NO extra MinMax scaling before prediction.
# ---------------------------

import os
import numpy as np
import gradio as gr
import cv2
from PIL import Image
from joblib import load
from sklearn.base import BaseEstimator, TransformerMixin
from skimage.color import rgb2gray
from skimage.util import img_as_ubyte, img_as_float
from skimage import morphology, filters, segmentation, exposure, feature, transform
from scipy.ndimage import convolve, gaussian_gradient_magnitude, distance_transform_edt
from scipy.ndimage import label as nd_label

# ---------------------------
# Versions (debug)
# ---------------------------
try:
    import sklearn, scipy, skimage
    print(
        "VERSIONS ▶",
        "NumPy:", np.__version__,
        "| SciPy:", scipy.__version__,
        "| scikit-learn:", sklearn.__version__,
        "| scikit-image:", skimage.__version__,
        "| OpenCV:", cv2.__version__,
    )
except Exception as _e:
    print("Could not print versions:", _e)

# ---------------------------
# Paths
# ---------------------------
MODEL_PATH = os.path.join("pkl_files", "best_random_forest_model.pkl")
PREPROCESSOR_PATH = os.path.join("pkl_files", "preprocessing_pipeline.pkl")

# ---------------------------
# Preprocessing functions (as in your code)
# ---------------------------
def anisotropic_diffusion_filter(image, alpha=0.1, beta=0.1, iterations=3):
    image = img_as_float(image.copy())
    for _ in range(iterations):
        gradient_magnitude = gaussian_gradient_magnitude(image, sigma=1)
        c = 1.0 / (1.0 + (gradient_magnitude / beta) ** 2)
        diff_north = convolve(image, np.array([[0, 1, 0],
                                               [0, -1, 0],
                                               [0, 0, 0]]))
        diff_south = convolve(image, np.array([[0, 0, 0],
                                               [0, -1, 0],
                                               [0, 1, 0]]))
        diff_east = convolve(image, np.array([[0, 0, 0],
                                              [0, -1, 1],
                                              [0, 0, 0]]))
        diff_west = convolve(image, np.array([[0, 0, 0],
                                              [1, -1, 0],
                                              [0, 0, 0]]))
        image += alpha * (c * diff_north + c * diff_south + c * diff_east + c * diff_west)
    return img_as_ubyte(image)

def skull_stripping(image, se_closing=None, se_erosion=None, skull_remove_area=2000):
    if se_closing is None:
        se_closing = morphology.disk(15)
    if se_erosion is None:
        se_erosion = morphology.disk(30)
    threshold_value = filters.threshold_otsu(image)
    binary_image = image > threshold_value
    filled_image = morphology.closing(binary_image, se_closing)
    filled_image = morphology.remove_small_holes(filled_image, area_threshold=skull_remove_area)
    eroded_image = morphology.erosion(filled_image, se_erosion)
    return np.where(eroded_image, image, 0)

def top_hat_filtering(image, disk_size=30):
    footprint = morphology.disk(disk_size)
    return morphology.white_tophat(image, footprint)

def contrast_enhancement(image):
    contrasted_image = exposure.equalize_hist(image)
    contrasted_image = (contrasted_image - np.min(contrasted_image)) / (np.max(contrasted_image) - np.min(contrasted_image))
    return img_as_ubyte(contrasted_image)

def get_binary(image, thresh=None):
    if thresh is None:
        thresh = filters.threshold_otsu(image)
    binary_image = image > thresh
    return binary_image, thresh

def watershed_segmentation(image, se_peak_local=np.ones((3, 3))):
    distance = distance_transform_edt(image)
    local_maxi = feature.peak_local_max(distance, labels=image, footprint=se_peak_local, exclude_border=False)
    local_maxi_mask = np.zeros_like(image, dtype=bool)
    if local_maxi.size:
        local_maxi_mask[tuple(local_maxi.T)] = True
    markers = nd_label(local_maxi_mask)[0]
    segmented_image = segmentation.watershed(-distance, markers, mask=image)
    nbr_labels = np.max(segmented_image) if segmented_image.size else 0
    return segmented_image, nbr_labels

def apply_morphological_operations(segmented_image):
    if not isinstance(segmented_image, np.ndarray) or segmented_image.ndim != 2:
        return None, None
    closed_image = morphology.closing(segmented_image, morphology.disk(6))
    opened_image = morphology.opening(closed_image, morphology.disk(5))
    return closed_image, opened_image

# ---------------------------
# ImagePreprocessor class (exact shape & behavior)
# NOTE: transform() RETURNS FLATTENED (UNSCALED) FEATURES — this matches your GUI code.
# ---------------------------
class ImagePreprocessor(BaseEstimator, TransformerMixin):
    def __init__(self):
        pass

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        processed_images = []
        for image in X:
            try:
                adf_filtered_image = anisotropic_diffusion_filter(image)
                skull_stripped_image = skull_stripping(adf_filtered_image)
                tophat_image = top_hat_filtering(skull_stripped_image)
                contrasted_image = contrast_enhancement(tophat_image)
                binary_image, _ = get_binary(contrasted_image, thresh=230)
                segmented_image, _ = watershed_segmentation(binary_image, morphology.disk(10))
                _, opened_image = apply_morphological_operations(segmented_image)

                # Resize to 256x256 for consistency, preserving range
                resized_opened_image = transform.resize(
                    opened_image, (256, 256), anti_aliasing=True, preserve_range=True
                )
                if resized_opened_image.max() > 0:
                    resized_opened_image = (resized_opened_image / resized_opened_image.max()) * 255
                resized_opened_image = resized_opened_image.astype(np.uint8)

                flattened_image = resized_opened_image.flatten().reshape(1, -1)  # <-- UNSCALED
                processed_images.append(flattened_image)
            except Exception as e:
                print(f"Error processing image: {e}")
                # fallback to a zero vector so vstack doesn't crash
                processed_images.append(np.zeros((1, 256 * 256), dtype=np.uint8))

        return np.vstack(processed_images)

# ---------------------------
# Load preprocessor (from .pkl) OR fall back to the class above
# ---------------------------
if os.path.exists(PREPROCESSOR_PATH):
    try:
        preprocessor = load(PREPROCESSOR_PATH)
        print("[INFO] Preprocessor loaded from:", PREPROCESSOR_PATH)
    except Exception as e:
        print(f"[WARN] Could not load preprocessor: {e}")
        preprocessor = ImagePreprocessor()
        print("[INFO] Using in-code ImagePreprocessor fallback.")
else:
    preprocessor = ImagePreprocessor()
    print("[INFO] Preprocessor .pkl not found. Using in-code ImagePreprocessor.")

# ---------------------------
# Load Random Forest model
# ---------------------------
model = None
try:
    model = load(MODEL_PATH)
    print("[INFO] ✅ Random Forest loaded:", MODEL_PATH)
except Exception as e:
    print(f"[ERROR] Could not load model from {MODEL_PATH}: {e}")

# ---------------------------
# Samples: extension-agnostic (.png/.jpg/.jpeg/.tif/.tiff)
# ---------------------------
SAMPLES_DIR = "samples"

# Use base names only; we'll resolve the extension at runtime.
SAMPLE_BASES = {
    "Sample A": "healthy_1",
    "Sample B": "healthy_2",
    "Sample C": "tumor_1",
    "Sample D": "tumor_2",
}

ALLOWED_EXTS = [".png", ".jpg", ".jpeg", ".tif", ".tiff"]

def resolve_sample_path(base_name: str):
    """Return the first existing path for base_name with any allowed extension."""
    for ext in ALLOWED_EXTS:
        p = os.path.join(SAMPLES_DIR, base_name + ext)
        if os.path.exists(p):
            return p
    return None

def load_sample(choice: str):
    """Load a sample MRI (RGB numpy array). Handles PNG/JPG/TIF/TIFF transparently."""
    base = SAMPLE_BASES.get(choice)
    if not base:
        print(f"[WARN] Unknown sample key: {choice}")
        return None
    path = resolve_sample_path(base)
    if not path:
        print(f"[WARN] No file found for {base} with allowed extensions {ALLOWED_EXTS}")
        return None

    # Load first page/frame; convert to RGB to ensure 3 channels
    with Image.open(path) as im:
        try:
            im.seek(0)  # for multi-page TIFFs
        except Exception:
            pass
        img = im.convert("RGB")
    return np.array(img)

# ---------------------------
# GUI helpers
# ---------------------------
def resize_for_visualization(flattened_array, target_size=(256, 256)):
    reshaped_array = flattened_array[: np.prod(target_size)].reshape(target_size)
    reshaped_array = (reshaped_array - reshaped_array.min()) / (reshaped_array.max() - reshaped_array.min() + 1e-8)
    reshaped_array = (reshaped_array * 255).astype(np.uint8)
    return reshaped_array

def preprocess_image_gui(image):
    try:
        grayscale_image = rgb2gray(image)
        processed_features = preprocessor.transform([grayscale_image])
        visualization_image = resize_for_visualization(processed_features.flatten())
        # return original image + preview for callers that need echo
        return image, visualization_image
    except Exception as e:
        import traceback
        print("⛔ Error in preprocessing (GUI):")
        traceback.print_exc()
        return image, None

def classify_image_gui(image):
    if model is None:
        return image, None, "Model not loaded"
    try:
        grayscale_image = rgb2gray(image)
        processed_features = preprocessor.transform([grayscale_image])  # <-- UNSCALED
        flattened_features = processed_features.flatten().reshape(1, -1)

        expected_size = getattr(model, "n_features_in_", flattened_features.shape[1])
        if flattened_features.shape[1] != expected_size:
            print(f"[WARN] Feature size {flattened_features.shape[1]} != model expects {expected_size}. Resizing.")
            flattened_features = np.resize(flattened_features, (1, expected_size))

        pred = model.predict(flattened_features)[0]
        label_mapping = {0: "Tumor Detected", 1: "Healthy"}
        label = label_mapping.get(pred, str(pred))

        visualization_image = resize_for_visualization(processed_features.flatten())
        # return original image + preview + text for callers that need echo
        return image, visualization_image, f"Result: {label}"
    except Exception as e:
        import traceback
        print("⛔ Error in classification (GUI):")
        traceback.print_exc()
        return image, None, "Error"

# ---- small wrappers to avoid echoing image_input (prevents event loops)
def _classify_noecho(image):
    _, vis, text = classify_image_gui(image)
    return vis, text

def _preprocess_noecho(image):
    _, vis = preprocess_image_gui(image)
    return vis

def _load_only(choice: str):
    # Set just the image; classification will be triggered by image_input.change
    return load_sample(choice)

# ---------------------------
# Gradio App Entry Point for Hugging Face
# ---------------------------
def build_gui():
    with gr.Blocks() as demo:
        gr.Markdown("## 🧠 Brain Tumor Detection — (Auto Detect)")

        with gr.Row():
            with gr.Column():
                image_input = gr.Image(label="Upload MRI Image", type="numpy", interactive=True, height=360)

                with gr.Group():
                    gr.Markdown("### Try sample MRIs")
                    sample_choice = gr.Radio(
                        choices=list(SAMPLE_BASES.keys()),
                        value="Sample A",
                        label="Choose a sample"
                    )
                    load_btn = gr.Button("Load & Detect")

                preprocess_button = gr.Button("Preprocess (optional)")
                preprocess_output = gr.Image(label="Preprocessed Image Preview", height=360)

            with gr.Column():
                classify_button = gr.Button("Classify (manual)")
                prediction_output = gr.Textbox(label="Prediction", interactive=False)

        # IMPORTANT: Do not write to image_input in this handler
        image_input.change(
            fn=_classify_noecho,
            inputs=image_input,
            outputs=[preprocess_output, prediction_output],
        )

        # Load sample -> set image only (triggers change handler once)
        load_btn.click(
            fn=_load_only,
            inputs=sample_choice,
            outputs=image_input,
        )

        # Preprocess (preview only), no echo to image_input
        preprocess_button.click(
            fn=_preprocess_noecho,
            inputs=image_input,
            outputs=[preprocess_output],
        )

        # Manual classify (no echo)
        classify_button.click(
            fn=_classify_noecho,
            inputs=image_input,
            outputs=[preprocess_output, prediction_output],
        )

    return demo

# ---------------------------
# Expose Gradio interface objects for Hugging Face
# ---------------------------
demo = build_gui()   # primary name HF looks for
app  = demo          # alias (some runners use 'app')
iface = demo         # alias (older examples use 'iface')

print("✅ Gradio app objects created:", type(demo))

# ---------------------------
# Run server (required so the app doesn't exit immediately)
# ---------------------------
if __name__ == "__main__":
    demo.queue()
    demo.launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("PORT", 7860)),
        show_error=True
    )
