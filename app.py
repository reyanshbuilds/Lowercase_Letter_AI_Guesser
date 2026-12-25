import string
import numpy as np
from PIL import Image
import streamlit as st
from streamlit_drawable_canvas import st_canvas
import tensorflow as tf

MODEL_PATH = "lowercase_letters_model.keras"
IMG_SIZE = 64
LETTERS = list(string.ascii_lowercase)  # ['a', 'b', ..., 'z']

st.set_page_config(page_title="Lowercase Letter Guesser", page_icon="✍️", layout="centered")


@st.cache_resource
def load_letter_model(path: str):
    return tf.keras.models.load_model(path)


def extract_canvas_rgba(canvas_result) -> np.ndarray | None:
    if canvas_result is None or canvas_result.image_data is None:
        return None
    arr = np.asarray(canvas_result.image_data)
    if arr.size == 0:
        return None
    return arr


def preprocess_drawing(rgba_array: np.ndarray, pad_pixels: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """Convert canvas RGBA image to a cropped, 64x64 normalized [0, 1] array."""
    # Convert to grayscale image without triggering Pillow deprecations
    if rgba_array.dtype != np.uint8:
        rgba_array = np.clip(rgba_array, 0, 255).astype(np.uint8)

    pil_img = Image.fromarray(rgba_array, mode="RGBA").convert("L")
    gray = np.asarray(pil_img, dtype=np.float32)

    # Crop around non-black strokes if any exist
    ink_mask = gray > 20
    if np.any(ink_mask):
        ys, xs = np.where(ink_mask)
        y_min = max(0, int(ys.min()) - pad_pixels)
        y_max = min(gray.shape[0], int(ys.max()) + pad_pixels + 1)
        x_min = max(0, int(xs.min()) - pad_pixels)
        x_max = min(gray.shape[1], int(xs.max()) + pad_pixels + 1)
        cropped = gray[y_min:y_max, x_min:x_max]
    else:
        cropped = gray

    resized_pil = Image.fromarray(cropped.astype(np.uint8), mode="L").resize(
        (IMG_SIZE, IMG_SIZE),
        resample=Image.Resampling.BILINEAR,
    )
    resized_gray = np.asarray(resized_pil, dtype=np.float32)
    normalized = resized_gray / 255.0  # Shape: (64, 64), values in [0.0, 1.0]
    model_input = np.expand_dims(normalized, axis=0)  # Shape: (1, 64, 64)
    return model_input, normalized


st.title("✍️ Lowercase Letter Guesser (`a`–`z`)")
st.write("Draw a lowercase letter in the box below and see what your CNN predicts.")

try:
    model = load_letter_model(MODEL_PATH)
except Exception as exc:
    st.error(f"Could not load `{MODEL_PATH}`: {exc}")
    st.info("Make sure `lowercase_letters_model.keras` is in the same folder as `app.py` (or update `MODEL_PATH`).")
    st.stop()

col_canvas, col_result = st.columns([1.1, 1])

with col_canvas:
    st.subheader("Draw Here")
    stroke_width = st.slider("Brush thickness", min_value=8, max_value=30, value=16)

    # Clear canvas cleanly by incrementing a key counter
    if "canvas_key" not in st.session_state:
        st.session_state.canvas_key = 0

    if st.button("Clear Canvas"):
        st.session_state.canvas_key += 1
        st.rerun()

    canvas_result = st_canvas(
        fill_color="rgba(0, 0, 0, 1)",
        stroke_width=stroke_width,
        stroke_color="#FFFFFF",
        background_color="#000000",
        height=280,
        width=280,
        drawing_mode="freedraw",
        key=f"lowercase_canvas_{st.session_state.canvas_key}",
    )

with col_result:
    st.subheader("Model Prediction")
    rgba = extract_canvas_rgba(canvas_result)

    if rgba is None or np.max(rgba[:, :, :3]) == 0:
        st.info("Draw a lowercase letter (`a`–`z`) on the black canvas to get a prediction.")
    else:
        model_input, preview_64 = preprocess_drawing(rgba)
        probabilities = model.predict(model_input, verbose=0)[0]

        pred_idx = int(np.argmax(probabilities))
        pred_letter = LETTERS[pred_idx]
        confidence = float(probabilities[pred_idx]) * 100.0

        st.metric(label="Predicted Letter", value=pred_letter, delta=f"{confidence:.1f}% confidence")

        st.caption("Preprocessed `64x64` model input:")
        st.image(preview_64, width=128, clamp=True)

        # Show top 3 guesses
        top3_indices = np.argsort(probabilities)[::-1][:3]
        st.markdown("**Top 3 Matches:**")
        for idx in top3_indices:
            st.write(f"- **`{LETTERS[idx]}`**: {probabilities[idx] * 100:.1f}%")
