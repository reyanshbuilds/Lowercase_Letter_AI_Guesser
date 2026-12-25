# Lowercase Letter Guesser ✍️

A handwritten lowercase-letter recognition project built with **TensorFlow/Keras** and **Streamlit**. Train a convolutional neural network (CNN) on lowercase letters from the EMNIST ByClass dataset, then draw a letter in a browser canvas to see the model's prediction.

This repository has two main scripts:
- **`model.py`**: Downloads/prepares training data, trains and evaluates the CNN, and saves the model.
- **`app.py`**: Loads the saved model and provides an interactive drawing-and-prediction interface.

## Features

- Recognizes handwritten lowercase English letters **a–z** (26 classes).
- Freehand drawing on a **280 × 280** black canvas with white strokes.
- Adjustable brush thickness (**8–30**) and a **Clear Canvas** button.
- Displays the predicted letter, confidence score, and **top three matches**.
- Shows a preview of the **64 × 64** image passed to the model.
- Uses Streamlit resource caching to avoid reloading the model on every interaction.

## Tech Stack

- Python 3.10+ (the code uses modern type-union annotations)
- TensorFlow / Keras
- TensorFlow Datasets
- NumPy
- Pillow (PIL)
- Streamlit
- `streamlit-drawable-canvas`

## Project Structure

```text
project/
├── model.py                       # CNN training and evaluation
├── app.py                         # Streamlit drawing interface
├── lowercase_letters_model.keras  # Generated after training
└── README.md
```

## Installation

1. Clone or download the project and open a terminal in its folder.
2. Create and activate a virtual environment (recommended):

   ```bash
   python -m venv .venv
   ```

   **Windows PowerShell:**

   ```powershell
   .venv\Scripts\Activate.ps1
   ```

   **macOS/Linux:**

   ```bash
   source .venv/bin/activate
   ```

3. Install the dependencies:

   ```bash
   python -m pip install numpy tensorflow tensorflow-datasets pillow streamlit streamlit-drawable-canvas
   ```

> Package compatibility depends on your Python version and operating system. If installation fails, check the packages' supported versions. A pinned `requirements.txt` is not included in the supplied files.

## Train the Model

Run:

```bash
python model.py
```

The training script:
1. Loads **EMNIST ByClass** training and test splits using TensorFlow Datasets. The dataset may need to download on first use.
2. Keeps labels **36–61**, corresponding to lowercase `a`–`z`, and remaps them to **0–25**.
3. Transposes each image, resizes it to **64 × 64**, and normalizes pixel values to **0–1**.
4. Shuffles training samples and trains a CNN for **15 epochs** with **batch size 128**.
5. Evaluates on the test split, prints test accuracy, and saves `lowercase_letters_model.keras`.

### CNN Architecture

- Input: `64 × 64` grayscale image
- Reshape to `64 × 64 × 1`
- Convolution layers with **32, 64, 128, and 256 filters**, each using a `3 × 3` kernel and ReLU activation
- Max-pooling after the first three convolution layers
- Flatten layer
- Dense layer with **512 units** and ReLU activation
- Dropout of **0.4**
- Output: **26-unit softmax** classifier

Training uses the **Adam** optimizer and **sparse categorical cross-entropy** loss, tracking accuracy.

**Note:** The provided source prints accuracy when run, but no trained model or actual accuracy result was supplied. Results depend on the training run.

## Launch the App

After training has produced `lowercase_letters_model.keras` in the same directory as `app.py`, run:

```bash
streamlit run app.py
```

Open the local URL shown in the terminal.

### How to Use

1. Draw one lowercase letter on the black canvas using the white brush.
2. Adjust **Brush thickness** if needed.
3. Read the **Predicted Letter**, confidence percentage, and **Top 3 Matches**.
4. Review the preprocessed 64 × 64 preview to see what the model receives.
5. Click **Clear Canvas** to try another letter.

Predictions update when the canvas data changes; there is no separate Submit button.

## How Prediction Works

`app.py` converts canvas RGBA pixels to grayscale, finds bright strokes using a threshold, crops around the strokes with padding, resizes the crop to **64 × 64**, and normalizes values to **0–1**. It passes the resulting `(1, 64, 64)` array into the trained CNN, then ranks the softmax probabilities to show the best three letter guesses.

## Limitations and Notes

- Only **lowercase English letters** are modeled. Digits, uppercase letters, and multiple-character inputs are outside the intended scope.
- Prediction confidence is a model output, **not a guarantee of correctness**.
- Training can be computationally intensive and requires enough memory for the preprocessed dataset arrays.
- The training script uses the EMNIST **test** split as validation data during training, then evaluates on that same split. For a more rigorous assessment, use a separate validation split and reserve the test set for final evaluation.
- Hand-drawn canvas strokes may differ from the EMNIST training images, reducing accuracy.
- The supplied files do not include a pretrained `.keras` model, so you must train one or provide a compatible saved model before launching the app.

## Future Improvements

- Add an independent validation set and a reproducible random seed.
- Save training history and plot learning curves.
- Evaluate with a confusion matrix and per-letter accuracy.
- Improve image centering and preserve aspect ratio when resizing drawings.
- Add example letters and optional prediction feedback.
- Provide a pinned `requirements.txt` and a downloadable trained model.

## License

No license was provided with the supplied source. Add a `LICENSE` file if you plan to distribute the project under a specific license.
