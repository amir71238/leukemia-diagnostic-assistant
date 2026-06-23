import streamlit as st
import joblib
import numpy as np
import cv2
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern

# Load the Ultimate model and scaler
model = joblib.load('leukemia_ultimate_26_model.pkl')
scaler = joblib.load('leukemia_ultimate_scaler.pkl')

st.title("Leukemia Diagnostic Assistant (Ultimate Edition)")
st.write("Upload a blood cell image to analyze 26 micro-features (Morphology, Color, GLCM, & LBP) for high-accuracy leukemia detection.")

uploaded_file = st.file_uploader("Upload cell image...", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, 1)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    st.image(img_rgb, caption='Uploaded Image', use_container_width=True)
    
    # Preprocessing
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if contours:
        main_contour = max(contours, key=cv2.contourArea)
        mask = np.zeros(gray.shape, dtype=np.uint8)
        cv2.drawContours(mask, [main_contour], -1, 255, -1)
        
        # 1. Morphology
        area = cv2.contourArea(main_contour)
        perimeter = cv2.arcLength(main_contour, True)
        circularity = (4 * np.pi * area) / (perimeter ** 2) if perimeter > 0 else 0
        x, y, w, h = cv2.boundingRect(main_contour)
        aspect_ratio = float(w) / h if h != 0 else 0
        rect_area = w * h
        extent = float(area) / rect_area if rect_area != 0 else 0
        hull = cv2.convexHull(main_contour)
        hull_area = cv2.contourArea(hull)
        solidity = float(area) / hull_area if hull_area != 0 else 0
        
        # 2. Color
        mean_val, std_val = cv2.meanStdDev(img_rgb, mask=mask)
        mean_r, mean_g, mean_b = mean_val[0][0], mean_val[1][0], mean_val[2][0]
        std_r, std_g, std_b = std_val[0][0], std_val[1][0], std_val[2][0]
        
        # 3. GLCM Texture
        glcm = graycomatrix(gray, distances=[1], angles=[0], levels=256, symmetric=True, normed=True)
        contrast = graycoprops(glcm, 'contrast')[0, 0]
        correlation = graycoprops(glcm, 'correlation')[0, 0]
        energy = graycoprops(glcm, 'energy')[0, 0]
        homogeneity = graycoprops(glcm, 'homogeneity')[0, 0]
        
        # 4. LBP Texture
        radius = 1
        n_points = 8 * radius
        lbp = local_binary_pattern(gray, n_points, radius, method='uniform')
        lbp_hist, _ = np.histogram(lbp[mask == 255], bins=np.arange(0, n_points + 3), density=True)
        
        # Combine all 26 features
        features_list = [
            area, perimeter, circularity, aspect_ratio, solidity, extent,
            mean_r, mean_g, mean_b, std_r, std_g, std_b,
            contrast, correlation, energy, homogeneity
        ]
        features_list.extend(lbp_hist.tolist())
        
        features = np.array([features_list])
        
        # Scale features
        features_scaled = scaler.transform(features)
        
        # Predict
        prediction = model.predict(features_scaled)
        
        if prediction[0] == 1:
            st.error("Result: Malignant (Leukemia detected) ⚠️")
        else:
            st.success("Result: Healthy (No leukemia detected) ✅")
    else:
        st.warning("Could not detect any cell in the image.")