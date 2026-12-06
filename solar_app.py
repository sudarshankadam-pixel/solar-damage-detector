import streamlit as st
import cv2
import numpy as np
from PIL import Image

st.set_page_config(page_title="Solar Panel Damage Detector", layout="wide")

st.title("☀️ Space Tech: Solar Panel Damage Detector")
st.write("Solar panel ki image upload karein aur damage (cracks / dark spots) check karein.")

# Sidebar se controls
st.sidebar.header("Detection Settings")
sensitivity = st.sidebar.slider("Darkness Threshold (Sensitivity)", 20, 150, 60)
min_area = st.sidebar.slider("Minimum Defect Area (pixels)", 50, 2000, 200)

uploaded_file = st.file_uploader("Solar Panel Image Upload Karein", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Image load aur RGB array mein convert karna
    pil_img = Image.open(uploaded_file)
    img = np.array(pil_img)

    # RGBA image ko 3-channel RGB mein badalna
    if img.ndim == 3 and img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_RGBA2RGB)

    result_img = img.copy()

    # 1. Grayscale conversion
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

    # 2. Noise kam karne ke liye Gaussian Blur
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    # 3. Thresholding: dark defects/cracks ko highlight karna
    _, thresh = cv2.threshold(blur, sensitivity, 255, cv2.THRESH_BINARY_INV)

    # 4. Contours (damaged regions) nikalna
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    defect_count = 0
    damaged_pixels = 0
    total_pixels = img.shape[0] * img.shape[1]

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area >= min_area:
            defect_count += 1
            damaged_pixels += area
            x, y, w, h = cv2.boundingRect(cnt)

            # Red bounding box aur label draw karna
            cv2.rectangle(result_img, (x, y), (x + w, y + h), (255, 0, 0), 3)
            cv2.putText(
                result_img,
                f"Defect #{defect_count}",
                (x, max(y - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 0, 0),
                2,
            )

    # Side-by-side comparison
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Original Image")
        st.image(img, use_container_width=True)
    with col2:
        st.subheader("Detected Damage")
        st.image(result_img, use_container_width=True)

    # Summary metrics
    damage_percent = (damaged_pixels / total_pixels) * 100
    st.divider()
    m1, m2, m3 = st.columns(3)
    m1.metric("Defects Found", defect_count)
    m2.metric("Damaged Area", f"{damage_percent:.2f}%")

    if damage_percent > 10:
        m3.error("Action: Isolate Damaged Panel")
    elif defect_count > 0:
        m3.warning("Action: Monitor & Reroute Power")
    else:
        m3.success("Action: Panel Normal")
else:
    st.info("Shuru karne ke liye ek solar panel image upload karein.")