import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
from src.data.loader import DataLoader
from src.utils.config import MODEL_SAVE_PATH, CLASS_NAMES, RESULTS_DIR

def evaluate_model():
    """
    Eğitilmiş modeli test seti üzerinde değerlendirir ve sonuçları görselleştirir.
    Confusion Matrix ve Sınıflandırma Raporu üretir.
    """
    # Sonuçlar klasörünü oluştur
    if not os.path.exists(RESULTS_DIR):
        os.makedirs(RESULTS_DIR)
        
    print("🚀 Değerlendirme Başlatılıyor...")
    
    # 1. Veri Yükleme
    loader = DataLoader()
    loader.load_metadata()
    loader.split_data()
    test_ds = loader.get_dataset('test')
    
    # 2. Model Yükleme
    model_path = os.path.join(MODEL_SAVE_PATH, 'best_model.keras')
    if not os.path.exists(model_path):
        print("⚠️ Model dosyası bulunamadı. Lütfen önce eğitimi tamamlayın.")
        return
        
    print(f"📥 Model yükleniyor: {model_path}")
    model = tf.keras.models.load_model(model_path)
    
    # 3. Tahmin Yapma
    print("🔮 Tahminler alınıyor (Bu işlem biraz sürebilir)...")
    # Test seti için gerçek etiketleri ve tahminleri topla
    y_true = []
    y_pred_probs = []
    
    for images, labels in test_ds:
        # labels one-hot encoded geliyor
        y_true.extend(np.argmax(labels.numpy(), axis=1))
        preds = model.predict(images, verbose=0)
        y_pred_probs.extend(preds)
        
    y_true = np.array(y_true)
    y_pred_probs = np.array(y_pred_probs)
    y_pred = np.argmax(y_pred_probs, axis=1)
    
    # 4. Metrikler ve Raporlama
    print("\n📊 Sınıflandırma Raporu:")
    report = classification_report(y_true, y_pred, target_names=CLASS_NAMES)
    print(report)
    
    # Raporu dosyaya kaydet
    with open(os.path.join(RESULTS_DIR, "classification_report.txt"), "w") as f:
        f.write(report)
        
    # 5. Confusion Matrix (Karmaşıklık Matrisi)
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
    plt.title('Confusion Matrix (Karmaşıklık Matrisi)')
    plt.ylabel('Gerçek Etiket')
    plt.xlabel('Tahmin Edilen Etiket')
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "confusion_matrix.png"))
    print(f"✅ Confusion Matrix kaydedildi: {os.path.join(RESULTS_DIR, 'confusion_matrix.png')}")
    
    # 6. Genel Başarım
    accuracy = np.mean(y_true == y_pred)
    print(f"\n🏆 Test Doğruluğu (Accuracy): {accuracy:.4f}")

if __name__ == "__main__":
    evaluate_model()
