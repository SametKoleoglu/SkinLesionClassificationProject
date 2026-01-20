# 🩺 Skin Lesion Classification (Cilt Lezyonu Sınıflandırma)

Bu proje, ISIC (International Skin Imaging Collaboration) veri setini kullanarak cilt lezyonlarını sınıflandırmak için geliştirilmiş, Derin Öğrenme tabanlı, uçtan uca profesyonel bir yapay zeka çözümüdür. Modern teknolojiler ve "Best Practice" yöntemler kullanılarak geliştirilmiştir.

## 🚀 Proje Hakkında

Proje, 7 farklı cilt lezyonu sınıfını (MEL, NV, BCC, AKIEC, BKL, DF, VASC) yüksek doğrulukla tespit etmeyi amaçlar. Dengesiz veri setleri (Imbalanced Data) ile başa çıkmak için ileri seviye teknikler kullanılmıştır.

### 🌟 Öne Çıkan Özellikler

*   **Derin Öğrenme Modeli:** Transfer Learning yöntemiyle **EfficientNetB0** mimarisi kullanılmıştır.
*   **Dengesiz Veri Yönetimi (Imbalanced Data Handling):**
    *   **Resampling:** Eğitim sırasında azınlık sınıfların temsilini artırmak için özel `tf.data` pipeline'ı.
    *   **Label Smoothing:** Modelin aşırı güvenini (overconfidence) önlemek ve genellemeyi artırmak için.
    *   **Focal Loss:** (Opsiyonel) Sınıf zorluğuna göre ağırlıklandırma.
*   **Modern Teknoloji Yığını:**
    *   **Backend:** FastAPI (Yüksek performanslı, asenkron REST API).
    *   **Frontend:** Streamlit (Modern, interaktif ve kullanıcı dostu arayüz).
    *   **ML Framework:** TensorFlow / Keras.
*   **Profesyonel Yapı:** Katmanlı mimari (src/api, src/data, src/models), modüler kod yapısı ve kapsamlı dokümantasyon.

## 📂 Proje Yapısı

```bash
AIProject/
├── data/                  # Veri seti klasörü (images/ ve GroundTruth.csv)
├── saved_models/          # Eğitilen model dosyaları (.keras)
├── results/               # Değerlendirme sonuçları (Confusion Matrix, Raporlar)
├── src/
│   ├── api/               # FastAPI backend kodları
│   │   └── main.py
│   ├── data/              # Veri yükleme ve işleme modülleri
│   │   ├── loader.py
│   │   └── preprocessing.py
│   ├── models/            # Model mimarisi, eğitim ve değerlendirme
│   │   ├── architecture.py
│   │   ├── train.py
│   │   └── evaluate.py
│   ├── ui/                # Streamlit frontend uygulaması
│   │   └── app.py
│   └── utils/             # Yardımcı fonksiyonlar ve konfigürasyon
│       └── config.py
├── venv/                  # Sanal ortam (Virtual Environment)
├── requirements.txt       # Bağımlılıklar
├── run_app.sh             # Uygulamayı başlatma scripti (Frontend + Backend)
├── start_api.sh           # Sadece API'yi başlatma scripti
├── LICENSE                # MIT Lisansı
└── README.md              # Proje dokümantasyonu
```

## 🛠️ Kurulum

Projeyi yerel ortamınızda çalıştırmak için aşağıdaki adımları izleyin:

1.  **Depoyu Klonlayın:**
    ```bash
    git clone https://github.com/SametKoleoglu/SkinLesionClassificationProject.git
    cd AIProject
    ```

2.  **Sanal Ortamı Oluşturun ve Aktifleştirin:**
    ```bash
    python3 -m venv venv
    source venv/bin/activate  # Mac/Linux
    # venv\Scripts\activate   # Windows
    ```

3.  **Bağımlılıkları Yükleyin:**
    ```bash
    pip install -r requirements.txt
    ```

4.  **Veri Setini Hazırlayın:**
    *   ISIC veri setini indirin.
    *   Görüntüleri `data/images/` klasörüne, `GroundTruth.csv` dosyasını `data/` klasörüne yerleştirin.

## 🏃‍♂️ Kullanım

### 1. Modeli Eğitme
Modeli sıfırdan eğitmek için:
```bash
PYTHONPATH=. python src/models/train.py
```
*Bu işlem, veri setini işler, modeli eğitir, en iyi ağırlıkları `saved_models/` altına kaydeder ve sonuçları `results/` klasörüne raporlar.*

### 2. Uygulamayı Başlatma (Frontend + Backend)
Tek bir komutla tüm sistemi ayağa kaldırın:
```bash
./run_app.sh
```
*   **Streamlit Arayüzü:** `http://localhost:8501`
*   **FastAPI Backend:** `http://localhost:8000`
*   **API Dokümantasyonu:** `http://localhost:8000/docs`

## 📊 Model Performansı

Model, sınıf dengesizliği göz önünde bulundurularak optimize edilmiştir.
*   **Recall (Duyarlılık):** Özellikle **Melanoma (MEL)** ve **Vascular Lesion (VASC)** gibi kritik sınıflarda yüksek başarı hedeflenmiştir.
*   **Değerlendirme:** Eğitim sonrası `results/` klasöründe `confusion_matrix.png` ve `classification_report.txt` dosyaları oluşturulur.

## 🤝 Katkıda Bulunma

1.  Forklayın.
2.  Feature branch oluşturun (`git checkout -b feature/YeniOzellik`).
3.  Değişikliklerinizi commit'leyin (`git commit -m 'Yeni özellik eklendi'`).
4.  Branch'inizi pushlayın (`git push origin feature/YeniOzellik`).
5.  Pull Request açın.

## 📄 Lisans

Bu proje [MIT Lisansı](LICENSE) ile lisanslanmıştır.
