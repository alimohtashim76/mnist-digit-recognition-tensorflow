# app.py
import streamlit as st
import numpy as np
from tensorflow.keras.models import load_model
from PIL import Image, ImageOps
import cv2
from streamlit_drawable_canvas import st_canvas


# Load the trained model
model = load_model("mnist_digit_model.h5")

st.title("MNIST Digit Recognition")
st.write("Draw a digit (0-9) below and let the AI recognize it!")

# Create a canvas to draw
canvas_size = 280  # 10x scale of 28x28 MNIST
drawing = st_canvas(
    stroke_width=6,
    stroke_color="#FFFFFF",
    background_color="#000000",
    height=280,
    width=280,
    drawing_mode="freedraw",
    key="canvas"
)


if st.button("Predict"):
    if drawing.image_data is not None:

        img = drawing.image_data[:, :, 0]  # grayscale
        img = 255 - img                    # invert

        # Smooth like MNIST
        img = cv2.GaussianBlur(img, (5, 5), 0)

        # Find bounding box
        coords = np.column_stack(np.where(img > 30))
        if coords.size == 0:
            st.warning("Draw a digit first!")
        else:
            y0, x0 = coords.min(axis=0)
            y1, x1 = coords.max(axis=0)

            digit = img[y0:y1+1, x0:x1+1]

            # Resize digit to 20x20
            digit = cv2.resize(digit, (20, 20), interpolation=cv2.INTER_AREA)

            # Create 28x28 canvas
            canvas = np.zeros((28, 28), dtype=np.float32)

            # Center digit
            y_offset = (28 - 20) // 2
            x_offset = (28 - 20) // 2
            canvas[y_offset:y_offset+20, x_offset:x_offset+20] = digit

            # Normalize
            canvas = canvas / 255.0
            canvas = canvas.reshape(1, 28, 28)

            # Predict
            pred = model.predict(canvas)
            digit_pred = np.argmax(pred)
            confidence = np.max(pred)

            st.subheader(f"Predicted Digit: {digit_pred}")
            st.write(f"Confidence: {confidence*100:.2f}%")

            st.image(canvas.reshape(28,28), width=100, caption="Model Input")


