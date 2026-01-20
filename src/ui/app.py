import streamlit as st
import requests
from PIL import Image
import io

# Sayfa Konfigürasyonu (Page Config) - En başta olmalı
st.set_page_config(
    page_title="AI Dermatolog - Cilt Lezyonu Analizi",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)

# API Adresi
API_URL = "http://localhost:8000/predict"

# CSS ile Özel Tasarım (Modern ve Şık)
st.markdown("""
<style>
    .main {
        background-color: #f5f5f5;
    }
    .stButton>button {
        color: white;
        background-color: #4CAF50;
        border-radius: 10px;
        padding: 10px 24px;
        font-weight: bold;
        border: none;
    }
    .stButton>button:hover {
        background-color: #45a049;
    }
    .title-text {
        color: #2c3e50;
        font-family: 'Helvetica Neue', sans-serif;
        text-align: center;
        font-weight: 700;
        padding-bottom: 20px;
    }
    .subtitle-text {
        color: #7f8c8d;
        text-align: center;
        font-size: 1.2rem;
        margin-bottom: 30px;
    }
    .result-box {
        background-color: white;
        padding: 20px;
        border-radius: 15px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        text-align: center;
        margin-top: 20px;
    }
    .confidence-high {
        color: #27ae60;
        font-weight: bold;
    }
    .confidence-medium {
        color: #f39c12;
        font-weight: bold;
    }
    .confidence-low {
        color: #c0392b;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

# Başlık Alanı
st.markdown("<h1 class='title-text'>🩺 AI Dermatolog: Akıllı Cilt Lezyonu Analizi</h1>", unsafe_allow_html=True)
st.markdown("<p class='subtitle-text'>Yapay zeka destekli, hızlı ve güvenilir cilt lezyonu sınıflandırma sistemi.</p>", unsafe_allow_html=True)

# Kenar Çubuğu (Sidebar)
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/3004/3004458.png", width=100)
    st.title("Hakkında")
    st.info(
        """
        Bu uygulama, derin öğrenme (EfficientNet) kullanarak cilt lezyonlarını 7 farklı sınıfta analiz eder.
        
        **Sınıflar:**
        - **MEL:** Melanoma
        - **NV:** Melanocytic nevus
        - **BCC:** Basal cell carcinoma
        - **AKIEC:** Actinic keratosis
        - **BKL:** Benign keratosis
        - **DF:** Dermatofibroma
        - **VASC:** Vascular lesion
        """
    )
    st.markdown("---")
    st.caption("Geliştirici: Samet Koleoğlu | AI Project")

# Ana İçerik - İki Kolonlu Yapı
col1, col2 = st.columns([1, 1], gap="large")

with col1:
    st.markdown("### 📤 Görüntü Yükleme")
    uploaded_file = st.file_uploader("Analiz edilecek cilt lezyonu fotoğrafını yükleyin", type=["jpg", "jpeg", "png"])

    if uploaded_file is not None:
        # Görüntüyü göster
        image = Image.open(uploaded_file)
        st.image(image, caption='Yüklenen Görüntü', use_container_width=True)
    else:
        st.info("Lütfen bir resim dosyası (.jpg, .png) yükleyin.")

with col2:
    st.markdown("### 🔍 Analiz Sonuçları")
    
    if uploaded_file is not None:
        analyze_button = st.button("Analizi Başlat", use_container_width=True)
        
        if analyze_button:
            with st.spinner('Yapay zeka görüntüyü inceliyor...'):
                try:
                    # Dosyayı API'ye gönder
                    # Dosya işaretçisini başa al
                    uploaded_file.seek(0)
                    files = {"file": (uploaded_file.name, uploaded_file, uploaded_file.type)}
                    response = requests.post(API_URL, files=files)
                    
                    if response.status_code == 200:
                        result = response.json()
                        prediction = result['prediction']
                        confidence = result['confidence']
                        all_scores = result['all_scores']
                        
                        # Güven skoruna göre renk belirleme
                        conf_percent = confidence * 100
                        if conf_percent > 85:
                            conf_class = "confidence-high"
                            icon = "✅"
                        elif conf_percent > 60:
                            conf_class = "confidence-medium"
                            icon = "⚠️"
                        else:
                            conf_class = "confidence-low"
                            icon = "❓"

                        # Sonuç Kartı
                        st.markdown(f"""
                        <div class='result-box'>
                            <h3>Tespit Edilen Sınıf</h3>
                            <h2 style='color: #2c3e50;'>{prediction}</h2>
                            <p class='{conf_class}'>Güven Skoru: %{conf_percent:.2f} {icon}</p>
                        </div>
                        """, unsafe_allow_html=True)
                        
                        # Detaylı Grafikler
                        st.markdown("#### Olasılık Dağılımı")
                        st.bar_chart(all_scores)
                        
                        # Açıklama
                        st.success("Analiz başarıyla tamamlandı.")
                        
                    else:
                        st.error(f"Hata oluştu! API Durum Kodu: {response.status_code}")
                        st.error(response.text)
                        
                except requests.exceptions.ConnectionError:
                    st.error("API'ye bağlanılamadı! Lütfen arka uç sunucusunun (FastAPI) çalıştığından emin olun.")
                except Exception as e:
                    st.error(f"Beklenmeyen bir hata oluştu: {str(e)}")
    else:
        st.write("Analiz sonuçlarını görmek için lütfen sol taraftan bir görüntü yükleyin.")

# Alt Bilgi
st.markdown("---")
st.markdown("<div style='text-align: center; color: grey;'>© 2026 AI Dermatolog Projesi. Tüm hakları saklıdır.</div>", unsafe_allow_html=True)
