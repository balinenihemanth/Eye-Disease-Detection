import streamlit as st
import tensorflow as tf
import numpy as np
import cv2
from PIL import Image

# -------- CONFIG --------
st.set_page_config(page_title="Eye Disease AI", layout="wide")

# -------- LOAD MODEL --------
model = tf.keras.models.load_model("mobilenet_capstone_model.h5")
class_names = ['cataract', 'diabetic_retinopathy', 'glaucoma', 'normal']

# -------- TITLE --------
st.title("👁️ AI Eye Disease Detection System")
st.markdown("Upload a retinal image to detect disease with explainability")

# -------- FILE UPLOAD --------
uploaded_file = st.file_uploader("Upload Retinal Image", type=["jpg","png","jpeg"])

# -------- FUNCTION: GRAD-CAM --------
def get_gradcam(img_array):
    last_conv_layer = "Conv_1"

    grad_model = tf.keras.models.Model(
        inputs=model.input,
        outputs=[model.get_layer(last_conv_layer).output, model.output]
    )

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array)
        loss = tf.reduce_max(predictions)

    grads = tape.gradient(loss, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0,1,2))

    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)

    heatmap = np.maximum(heatmap, 0) / np.max(heatmap)
    heatmap = cv2.resize(heatmap, (224,224))
    heatmap = np.uint8(255 * heatmap)

    return heatmap

# -------- MAIN --------
if uploaded_file:

    col1, col2 = st.columns(2)

    image = Image.open(uploaded_file)
    img = image.resize((224,224))
    img = np.array(img) / 255.0
    img_array = np.expand_dims(img, axis=0)

    # Prediction
    pred = model.predict(img_array)
    pred_class = np.argmax(pred)
    confidence = np.max(pred)

    # Grad-CAM
    heatmap = get_gradcam(img_array)

    # Overlay
    heatmap_color = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    overlay = heatmap_color * 0.4 + img*255
    overlay = np.uint8(overlay)

    # Masked image (trust test)
    threshold = np.percentile(heatmap, 80)
    masked_img = img.copy()
    masked_img[heatmap > threshold] = 0

    masked_array = np.expand_dims(masked_img, axis=0)
    pred_after = model.predict(masked_array)
    confidence_after = np.max(pred_after)

    drop = confidence - confidence_after

    # -------- DISPLAY --------

    with col1:
        st.image(image, caption="Original Image")

        st.subheader("Prediction")
        st.success(f"{class_names[pred_class]}")
        st.write(f"Confidence: {confidence:.2f}")

    with col2:
        st.image(overlay, caption="Grad-CAM Explanation")

    st.markdown("---")

    col3, col4 = st.columns(2)

    with col3:
        st.image(masked_img, caption="Important Regions Removed")

    with col4:
        st.subheader("Trust Validation (Confidence Drop)")
        st.write(f"Before: {confidence:.2f}")
        st.write(f"After: {confidence_after:.2f}")
        st.write(f"Drop: {drop:.2f}")

        if drop > 0.25:
            st.success("Strong Explanation ✅")
        elif drop > 0.10:
            st.warning("Moderate Explanation ⚠️")
        else:
            st.error("Weak Explanation ❌")