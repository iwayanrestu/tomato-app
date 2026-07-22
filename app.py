import streamlit as st
import cv2
import numpy as np
import pandas as pd
import joblib

# ==========================================================
# LOAD MODEL
# ==========================================================

model = joblib.load("svm_model.pkl")
scaler = joblib.load("scaler.pkl")
encoder = joblib.load("label_encoder.pkl")

# ==========================================================
# PAGE CONFIG
# ==========================================================

st.set_page_config(
    page_title="Klasifikasi Kelayakan Tomat",
    page_icon="🍅",
    layout="wide"
)

# ==========================================================
# CSS
# ==========================================================

st.markdown("""
<style>

.main{
    background-color:#F8F9FA;
}

.block-container{
    padding-top:2rem;
    padding-bottom:2rem;
}

.header{

    background:linear-gradient(90deg,#C62828,#E53935);

    padding:25px;

    border-radius:15px;

    color:white;

    text-align:center;

    margin-bottom:20px;

}

.info-box{

    background:white;

    padding:20px;

    border-radius:12px;

    border:1px solid #E5E7EB;

    margin-bottom:15px;

}

.upload-box{

    background:white;

    padding:15px;

    border-radius:12px;

    border:1px solid #E5E7EB;

}

.footer{

    text-align:center;

    color:gray;

    font-size:13px;

}

</style>
""",
unsafe_allow_html=True)

# ==========================================================
# HEADER
# ==========================================================

st.markdown("""
<div class="header">

<h1>🍅 Klasifikasi Kelayakan Tomat</h1>

<p style="font-size:18px;">
Menggunakan Ekstraksi Fitur HSV dan
Support Vector Machine (SVM)
</p>

</div>
""",
unsafe_allow_html=True)

# ==========================================================
# DESKRIPSI
# ==========================================================

st.markdown("""
<div class="info-box">

### Tentang Aplikasi

Aplikasi ini merupakan implementasi model klasifikasi kelayakan tomat
berdasarkan karakteristik warna **Hue**, **Saturation**, dan **Value (HSV)**.

Model klasifikasi dibangun menggunakan algoritma
**Support Vector Machine (SVM)** dengan fitur:

- Hue Mean
- Hue Standard Deviation
- Saturation Mean
- Saturation Standard Deviation
- Value Mean
- Value Standard Deviation

Hasil prediksi yang ditampilkan berupa:

- Hasil segmentasi objek
- Prediksi kelas (Layak / Tidak Layak)
- Tingkat keyakinan model (Confidence)
- Probabilitas masing-masing kelas
- Analisis karakteristik HSV
- Kriteria penilaian berdasarkan adaptasi SNI 01-3162-1992

</div>
""",
unsafe_allow_html=True)

# ==========================================================
# UPLOAD
# ==========================================================

st.subheader("📤 Upload Citra")

uploaded = st.file_uploader(
    "Pilih gambar tomat",
    type=["jpg","jpeg","png"]
)

st.caption(
    "Format yang didukung: JPG, JPEG, PNG"
)

st.divider()
# ==========================================================
# PROSES PREDIKSI
# ==========================================================

if uploaded is not None:

    # ======================================================
    # MEMBACA GAMBAR
    # ======================================================

    file_bytes = np.asarray(
        bytearray(uploaded.read()),
        dtype=np.uint8
    )

    image = cv2.imdecode(
        file_bytes,
        cv2.IMREAD_COLOR
    )

    if image is None:

        st.error("Gagal membaca gambar.")

        st.stop()

    original = image.copy()

    # ======================================================
    # KONVERSI RGB → HSV
    # ======================================================

    hsv = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2HSV
    )

    # ======================================================
    # SEGMENTASI OBJEK
    # ======================================================

    S_channel = hsv[:, :, 1]

    _, mask = cv2.threshold(

        S_channel,

        0,

        255,

        cv2.THRESH_BINARY + cv2.THRESH_OTSU

    )

    kernel = cv2.getStructuringElement(

        cv2.MORPH_ELLIPSE,

        (5,5)

    )

    mask = cv2.morphologyEx(

        mask,

        cv2.MORPH_OPEN,

        kernel

    )

    mask = cv2.morphologyEx(

        mask,

        cv2.MORPH_CLOSE,

        kernel

    )

    contours, _ = cv2.findContours(

        mask,

        cv2.RETR_EXTERNAL,

        cv2.CHAIN_APPROX_SIMPLE

    )

    if len(contours) == 0:

        st.warning(
            "Objek tomat tidak berhasil dideteksi."
        )

        st.stop()

    largest = max(
        contours,
        key=cv2.contourArea
    )

    mask_final = np.zeros_like(mask)

    cv2.drawContours(

        mask_final,

        [largest],

        -1,

        255,

        thickness=cv2.FILLED

    )

    result = cv2.bitwise_and(

        image,

        image,

        mask=mask_final

    )

    # ======================================================
    # EKSTRAKSI FITUR HSV
    # ======================================================

    H = hsv[:,:,0][mask_final>0]

    S = hsv[:,:,1][mask_final>0]

    V = hsv[:,:,2][mask_final>0]

    fitur = pd.DataFrame([{

        "Hue_Mean":np.mean(H),

        "Hue_STD":np.std(H),

        "Sat_Mean":np.mean(S),

        "Sat_STD":np.std(S),

        "Val_Mean":np.mean(V),

        "Val_STD":np.std(V)

    }])

    # ======================================================
    # STANDARDISASI
    # ======================================================

    fitur_scaled = scaler.transform(
        fitur
    )

    # ======================================================
    # PREDIKSI
    # ======================================================

    prediksi = model.predict(
        fitur_scaled
    )

    hasil = encoder.inverse_transform(
        prediksi
    )[0]

    # ======================================================
    # CONFIDENCE
    # ======================================================

    probability = model.predict_proba(
        fitur_scaled
    )[0]

    confidence = np.max(
        probability
    )

    prob_layak = probability[0]

    prob_tidak = probability[1]

    decision = model.decision_function(
        fitur_scaled
    )[0]

    # ======================================================
    # INTERPRETASI CONFIDENCE
    # ======================================================

    if confidence >= 0.95:

        confidence_level = "Sangat Tinggi"

        confidence_desc = """
Model memiliki tingkat keyakinan yang sangat tinggi
terhadap hasil prediksi citra.
"""

    elif confidence >= 0.85:

        confidence_level = "Tinggi"

        confidence_desc = """
Model memiliki tingkat keyakinan yang tinggi
terhadap hasil prediksi citra.
"""

    elif confidence >= 0.70:

        confidence_level = "Sedang"

        confidence_desc = """
Model cukup yakin terhadap hasil prediksi,
namun karakteristik citra masih memiliki
kemiripan dengan kelas lainnya.
"""

    else:

        confidence_level = "Rendah"

        confidence_desc = """
Model memiliki tingkat keyakinan yang rendah.

Karakteristik citra berada cukup dekat
dengan batas pemisah antar kelas sehingga
hasil prediksi perlu diinterpretasikan
dengan lebih hati-hati.
"""

    # ======================================================
    # HASIL SEMENTARA
    # (akan digunakan pada Bagian 2B)
    # ======================================================

    st.subheader("🖼️ Hasil Segmentasi")

    col1, col2 = st.columns(2)

    with col1:

        st.image(

            cv2.cvtColor(
                original,
                cv2.COLOR_BGR2RGB
            ),

            caption="Citra Asli",

            use_container_width=True

        )

    with col2:

        st.image(

            cv2.cvtColor(
                result,
                cv2.COLOR_BGR2RGB
            ),

            caption="Hasil Segmentasi",

            use_container_width=True

        )

    st.divider() 
        # ==========================================================
    # HASIL PREDIKSI
    # ==========================================================

    st.subheader("🎯 Hasil Prediksi")

    if hasil == "Layak":

        st.success("## 🟢 TOMAT LAYAK")

    else:

        st.error("## 🔴 TOMAT TIDAK LAYAK")

    st.write("")

    # ==========================================================
    # CONFIDENCE
    # ==========================================================

    st.subheader("📈 Tingkat Keyakinan Model")

    st.progress(float(confidence))

    col1, col2 = st.columns(2)

    with col1:

        st.metric(
            "Confidence",
            f"{confidence*100:.2f}%"
        )

    with col2:

        st.metric(
            "Interpretasi",
            confidence_level
        )

    st.info(confidence_desc)

    # ==========================================================
    # PROBABILITAS MASING-MASING KELAS
    # ==========================================================

    st.subheader("📊 Probabilitas Prediksi")

    c1, c2 = st.columns(2)

    with c1:

        st.metric(
            "🟢 Layak",
            f"{prob_layak*100:.2f}%"
        )

    with c2:

        st.metric(
            "🔴 Tidak Layak",
            f"{prob_tidak*100:.2f}%"
        )

    st.write("""

    Model menghitung kemungkinan citra termasuk ke dalam
    kedua kelas.

    Kelas dengan probabilitas terbesar dipilih sebagai
    hasil prediksi akhir.

    """)

    # ==========================================================
    # PENJELASAN CONFIDENCE
    # ==========================================================

    with st.expander("ℹ️ Penjelasan Confidence"):

        st.markdown("""

    ### Apa itu Confidence?

    Confidence menunjukkan **tingkat keyakinan model**
    terhadap hasil prediksi pada citra yang sedang diuji.

    Semakin besar nilainya,
    semakin yakin model terhadap kelas
    yang dipilih.

    Sebaliknya,
    nilai confidence yang rendah
    menunjukkan bahwa karakteristik citra
    masih memiliki kemiripan dengan kelas lain.

    **Confidence bukan merupakan nilai akurasi model**, melainkan tingkat keyakinan model terhadap **satu citra** yang sedang diprediksi.

    """)

    # ==========================================================
    # PENJELASAN PROBABILITAS
    # ==========================================================

    with st.expander("ℹ️ Penjelasan Probabilitas Prediksi"):

        st.markdown(f"""

    Pada citra ini diperoleh:

    - **Layak : {prob_layak*100:.2f}%**
    - **Tidak Layak : {prob_tidak*100:.2f}%**

    Model membandingkan kedua kemungkinan tersebut.

    Karena probabilitas kelas **{hasil}**
    lebih besar dibandingkan kelas lainnya,
    maka model menetapkan hasil prediksi
    sebagai **{hasil}**.

    """)

    # ==========================================================
    # DECISION FUNCTION
    # ==========================================================

    with st.expander("ℹ️ Informasi Decision Function"):

        st.metric(
            "Decision Function",
            f"{decision:.4f}"
        )

        st.write("""

    Decision Function menunjukkan posisi citra terhadap
    hyperplane yang dibentuk oleh algoritma
    Support Vector Machine (SVM).

    Nilai yang semakin jauh dari **0**
    menunjukkan bahwa model semakin yakin
    terhadap hasil prediksi.

    Sedangkan nilai yang mendekati **0**
    menunjukkan citra berada di dekat
    batas pemisah kedua kelas sehingga
    tingkat keyakinan model menjadi lebih rendah.

    """)

    # ==========================================================
    # RINGKASAN HASIL
    # ==========================================================

    st.markdown("---")

    st.subheader("📋 Ringkasan Hasil")

    if hasil == "Layak":

        st.success(f"""

    Model mengklasifikasikan citra sebagai **Layak**.

    Confidence sebesar **{confidence*100:.2f}%**
    menunjukkan model memiliki tingkat keyakinan
    **{confidence_level.lower()}**
    terhadap hasil prediksi.

    Probabilitas kelas Layak lebih tinggi
    dibandingkan kelas Tidak Layak sehingga
    model memilih kelas Layak sebagai hasil akhir.

    """)

    else:

        st.error(f"""

    Model mengklasifikasikan citra sebagai **Tidak Layak**.

    Confidence sebesar **{confidence*100:.2f}%**
    menunjukkan model memiliki tingkat keyakinan
    **{confidence_level.lower()}**
    terhadap hasil prediksi.

    Probabilitas kelas Tidak Layak lebih tinggi
    dibandingkan kelas Layak sehingga
    model memilih kelas Tidak Layak sebagai hasil akhir.

    """)

    st.divider()
   

    # ==========================================================
    # ANALISIS FITUR HSV
    # ==========================================================

    st.subheader("🎨 Analisis Fitur HSV")

    # ==========================
    # Hue
    # ==========================

    st.markdown("### 🟥 Hue")

    st.metric(
        "Hue Mean",
        f"{fitur['Hue_Mean'][0]:.2f}"
    )

    if fitur["Hue_Mean"][0] <= 10:

        st.write("""
    Hue menunjukkan warna dominan merah.
    Karakteristik ini umumnya ditemukan
    pada tomat yang telah matang dan
    lebih mendekati pola kelas Layak.
    """)

    elif fitur["Hue_Mean"][0] <= 20:

        st.write("""
    Hue menunjukkan warna merah hingga
    merah-oranye yang masih termasuk
    karakteristik umum tomat matang.
    """)

    else:

        st.write("""
    Hue mulai bergeser menuju oranye
    atau kecokelatan sehingga warna
    berbeda dibandingkan mayoritas
    kelas Layak.
    """)

    # ==========================
    # Saturation
    # ==========================

    st.markdown("### 🟩 Saturation")

    st.metric(
        "Saturation Mean",
        f"{fitur['Sat_Mean'][0]:.2f}"
    )

    if fitur["Sat_Mean"][0] >= 190:

        st.write("""
    Saturation tinggi menunjukkan
    warna masih pekat sehingga
    permukaan tomat tampak memiliki
    intensitas warna yang baik.
    """)

    elif fitur["Sat_Mean"][0] >= 150:

        st.write("""
    Saturation berada pada tingkat sedang.
    Intensitas warna mulai berkurang,
    namun masih cukup jelas.
    """)

    else:

        st.write("""
    Saturation rendah menunjukkan
    warna cenderung kusam sehingga
    karakteristik visual kurang kuat.
    """)

    # ==========================
    # Value
    # ==========================

    st.markdown("### ⬜ Value")

    st.metric(
        "Value Mean",
        f"{fitur['Val_Mean'][0]:.2f}"
    )

    if fitur["Val_Mean"][0] >= 120:

        st.write("""
    Value menunjukkan tingkat
    kecerahan citra yang tinggi.
    Permukaan tomat masih terlihat
    cukup cerah.
    """)

    elif fitur["Val_Mean"][0] >= 100:

        st.write("""
    Kecerahan citra berada pada
    kategori sedang.
    """)

    else:

        st.write("""
    Value rendah menunjukkan
    permukaan tomat cenderung
    lebih gelap.
    """)

    # ==========================
    # Standar Deviasi
    # ==========================

    st.markdown("### 📈 Variasi Warna")

    c1,c2,c3 = st.columns(3)

    with c1:

        st.metric(
            "Hue STD",
            f"{fitur['Hue_STD'][0]:.2f}"
        )

    with c2:

        st.metric(
            "Sat STD",
            f"{fitur['Sat_STD'][0]:.2f}"
        )

    with c3:

        st.metric(
            "Val STD",
            f"{fitur['Val_STD'][0]:.2f}"
        )

    st.info("""
    Standar deviasi digunakan untuk
    menggambarkan tingkat variasi warna
    pada permukaan tomat.

    Semakin kecil nilainya,
    warna permukaan cenderung
    lebih seragam.

    Semakin besar nilainya,
    warna permukaan semakin bervariasi.
    """)

    st.divider()

    # ==========================================================
    # KRITERIA PENILAIAN
    # ==========================================================

    st.subheader("📖 Kriteria Penilaian")

    tab1,tab2 = st.tabs([
        "🟢 Layak",
        "🔴 Tidak Layak"
    ])

    with tab1:

        st.success("""

    ### Kriteria Layak

    ✅ Warna merah atau merah-oranye

    ✅ Tidak terdapat pembusukan

    ✅ Tidak terdapat kerusakan fisik
    yang signifikan

    ✅ Permukaan buah bersih

    """)

    with tab2:

        st.error("""

    ### Kriteria Tidak Layak

    ❌ Terdapat pembusukan

    ❌ Bercak hitam atau cokelat

    ❌ Kerusakan fisik

    ❌ Penurunan mutu warna

    """)

    st.caption("""
    Kriteria di atas merupakan adaptasi
    Standar Nasional Indonesia (SNI) 01-3162-1992
    tentang Tomat Segar.

    Penelitian ini hanya menggunakan
    karakteristik visual yang dapat
    diamati melalui citra digital.
    """)

    st.divider()

    # ==========================================================
    # KESIMPULAN
    # ==========================================================

    st.subheader("📌 Kesimpulan")

    if hasil == "Layak":

        st.success(f"""
    Berdasarkan hasil analisis, model mengklasifikasikan citra sebagai **Layak**.

    Karakteristik warna HSV menunjukkan bahwa warna tomat masih berada pada
    rentang yang lebih dekat dengan kelas Layak pada data pelatihan.

    Nilai confidence sebesar **{confidence*100:.2f}%**
    menunjukkan bahwa model memiliki tingkat keyakinan
    **{confidence_level.lower()}** terhadap hasil prediksi.

    Hasil ini merupakan rekomendasi berdasarkan analisis
    fitur warna HSV menggunakan model Support Vector Machine (SVM),
    bukan berdasarkan pemeriksaan fisik buah secara langsung.
    """)

    else:

        st.error(f"""
    Berdasarkan hasil analisis, model mengklasifikasikan citra sebagai **Tidak Layak**.

    Karakteristik warna HSV pada citra lebih mendekati pola kelas
    Tidak Layak dibandingkan kelas Layak.

    Nilai confidence sebesar **{confidence*100:.2f}%**
    menunjukkan bahwa model memiliki tingkat keyakinan
    **{confidence_level.lower()}** terhadap hasil prediksi.

    Hasil ini merupakan rekomendasi berdasarkan analisis
    fitur warna HSV menggunakan model Support Vector Machine (SVM),
    bukan berdasarkan pemeriksaan fisik buah secara langsung.
    """)

    # ==========================================================
    # FOOTER
    # ==========================================================

    st.markdown("---")

    st.caption("""
    🍅 **Aplikasi Klasifikasi Kelayakan Tomat**

    Penelitian Skripsi Program Studi Sistem Informasi

    Model menggunakan ekstraksi fitur HSV dan algoritma Support Vector Machine (SVM)
    dengan acuan pelabelan berdasarkan adaptasi SNI 01-3162-1992.
    """)