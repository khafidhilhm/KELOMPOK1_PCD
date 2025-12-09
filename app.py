import streamlit as st
import numpy as np
import cv2
import tensorflow as tf
from PIL import Image
import json

# ==== LOAD MODEL ====
interpreter = tf.lite.Interpreter(model_path="soil_model_quantized.tflite")
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

IMG_SIZE = 220

# ==== LOAD CLASS NAMES ====
with open("class_names.json", "r") as f:
    class_names = json.load(f)

# ==== DATABASE REKOMENDASI TANAMAN ====
plant_recommendations = {
    "Alluvial soil": {
        "deskripsi": "Tanah aluvial adalah tanah yang terbentuk dari endapan lumpur sungai. Tanah ini sangat subur dan kaya akan nutrisi.",
        "karakteristik": ["Tekstur halus hingga sedang", "Drainase baik", "Kaya mineral", "pH netral hingga sedikit asam"],
        "tanaman": [
            {"nama": "Padi", "alasan": "Cocok karena tanah aluvial memiliki kandungan air dan nutrisi yang baik"},
            {"nama": "Tebu", "alasan": "Tumbuh optimal di tanah subur dengan drainase baik"},
            {"nama": "Jagung", "alasan": "Membutuhkan tanah yang kaya nutrisi dan drainase baik"},
            {"nama": "Kedelai", "alasan": "Cocok untuk tanah dengan tekstur sedang dan subur"},
            {"nama": "Sayuran (Bayam, Kangkung, Sawi)", "alasan": "Tumbuh subur di tanah yang kaya nutrisi"},
            {"nama": "Pisang", "alasan": "Memerlukan tanah yang lembab dan subur"}
        ]
    },
    "Black Soil": {
        "deskripsi": "Tanah hitam (regosol) kaya akan mineral dan bahan organik. Tanah ini memiliki kemampuan menahan air yang baik.",
        "karakteristik": ["Warna gelap", "Kandungan organik tinggi", "Menahan air dengan baik", "pH netral"],
        "tanaman": [
            {"nama": "Kapas", "alasan": "Tanaman utama untuk tanah hitam karena kemampuan menahan air"},
            {"nama": "Kacang Tanah", "alasan": "Cocok dengan tekstur tanah yang padat dan subur"},
            {"nama": "Gandum", "alasan": "Tumbuh baik di tanah dengan kandungan mineral tinggi"},
            {"nama": "Wijen", "alasan": "Toleran terhadap tanah yang menahan air"},
            {"nama": "Bunga Matahari", "alasan": "Membutuhkan tanah yang kaya nutrisi"},
            {"nama": "Kacang Hijau", "alasan": "Cocok untuk tanah dengan drainase sedang"}
        ]
    },
    "Clay soil": {
        "deskripsi": "Tanah liat memiliki partikel yang sangat halus dan padat. Tanah ini menahan air dengan baik tetapi drainase lambat.",
        "karakteristik": ["Tekstur halus dan lengket", "Drainase lambat", "Menahan nutrisi baik", "Mudah tergenang"],
        "tanaman": [
            {"nama": "Padi", "alasan": "Sangat cocok karena membutuhkan banyak air"},
            {"nama": "Kubis", "alasan": "Toleran terhadap tanah yang padat dan lembab"},
            {"nama": "Brokoli", "alasan": "Tumbuh baik di tanah liat yang kaya nutrisi"},
            {"nama": "Selada", "alasan": "Cocok untuk tanah yang menahan kelembaban"},
            {"nama": "Tomat", "alasan": "Dapat tumbuh di tanah liat dengan pengolahan yang baik"},
            {"nama": "Pohon Willow", "alasan": "Toleran terhadap tanah yang lembab dan padat"}
        ]
    },
    "Red soil": {
        "deskripsi": "Tanah merah terbentuk dari pelapukan batuan kristal. Tanah ini memiliki drainase baik tetapi kurang subur.",
        "karakteristik": ["Warna merah/kecoklatan", "Drainase sangat baik", "Kandungan besi tinggi", "pH asam"],
        "tanaman": [
            {"nama": "Kacang Tanah", "alasan": "Toleran terhadap tanah asam dan drainase baik"},
            {"nama": "Ubi Jalar", "alasan": "Cocok untuk tanah berpasir dengan drainase baik"},
            {"nama": "Singkong", "alasan": "Tumbuh baik di tanah yang kurang subur"},
            {"nama": "Kopi", "alasan": "Membutuhkan tanah asam dengan drainase baik"},
            {"nama": "Teh", "alasan": "Optimal di tanah asam dan berdrainase baik"},
            {"nama": "Kacang Merah", "alasan": "Toleran terhadap kondisi tanah yang kurang subur"}
        ]
    }
}

# ==== PREDIKSI FUNCTION ====
def predict_soil(image_array):
    image_array = image_array.astype("float32")
    interpreter.set_tensor(input_details[0]['index'], image_array)
    interpreter.invoke()
    output = interpreter.get_tensor(output_details[0]['index'])
    return output

# ==== STREAMLIT UI ====
st.title("Klasifikasi Tanah Menggunakan Model TFLite")
st.write("Unggah gambar tanah untuk mengklasifikasikan jenisnya.")

uploaded_file = st.file_uploader("Pilih gambar tanah", type=["png", "jpg", "jpeg"])

if uploaded_file:
    img = Image.open(uploaded_file).convert("RGB")
    st.image(img, caption="Gambar yang Diunggah", use_container_width=True)

    img_np = np.array(img)
    img_np = cv2.resize(img_np, (IMG_SIZE, IMG_SIZE))
    img_np = img_np / 255.0
    img_np = np.expand_dims(img_np, axis=0)

    # Predict
    pred = predict_soil(img_np)[0]
    class_idx = np.argmax(pred)
    confidence = float(np.max(pred) * 100)

    st.subheader("Hasil Prediksi")
    st.success(f"Jenis Tanah yang Diprediksi: **{class_names[class_idx]}**")
    st.write(f"Tingkat Kepercayaan: **{confidence:.2f}%**")
    
    # ==== REKOMENDASI TANAMAN ====
    st.markdown("---")
    st.subheader("🌾 Rekomendasi Tanaman yang Cocok")
    
    soil_type = class_names[class_idx]
    if soil_type in plant_recommendations:
        recommendation = plant_recommendations[soil_type]
        
        # Deskripsi Tanah
        st.markdown("### 📋 Tentang Jenis Tanah Ini")
        st.info(recommendation["deskripsi"])
        
        # Karakteristik
        st.markdown("### 🔍 Karakteristik Tanah")
        cols = st.columns(2)
        for idx, char in enumerate(recommendation["karakteristik"]):
            with cols[idx % 2]:
                st.markdown(f"✓ {char}")
        
        # Rekomendasi Tanaman
        st.markdown("### 🌱 Tanaman yang Direkomendasikan")
        
        for i, plant in enumerate(recommendation["tanaman"], 1):
            with st.expander(f"{i}. {plant['nama']}", expanded=(i <= 2)):
                st.write(f"**Alasan:** {plant['alasan']}")
                
                # Progress bar untuk visualisasi kesesuaian
                if i <= 3:
                    st.progress(0.9, text="Sangat Cocok")
                elif i <= 5:
                    st.progress(0.7, text="Cocok")
                else:
                    st.progress(0.6, text="Cukup Cocok")
        
        # Tips Tambahan
        st.markdown("### 💡 Tips Penanaman")
        st.warning("""
        **Catatan Penting:**
        - Lakukan uji pH tanah sebelum menanam
        - Perhatikan kebutuhan air setiap tanaman
        - Gunakan pupuk organik untuk meningkatkan kesuburan
        - Rotasi tanaman untuk menjaga kesehatan tanah
        """)
    else:
        st.warning("Data rekomendasi tanaman untuk jenis tanah ini belum tersedia.")
