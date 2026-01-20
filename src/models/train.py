import os
import tensorflow as tf
from src.data.loader import DataLoader
from src.models.architecture import build_model
from src.models.evaluate import evaluate_model
from src.utils.config import EPOCHS, MODEL_SAVE_PATH

def train():
    # 1. Veri Yükleme
    print("🚀 Veri Yükleme Başlatılıyor...")
    loader = DataLoader()
    loader.load_metadata()
    loader.split_data()
    
    train_ds, steps_per_epoch = loader.get_balanced_train_dataset()
    print(f"⚖️ Dengeli Veri Seti Hazırlandı. (Epoch başına {steps_per_epoch} adım)")
    val_ds = loader.get_dataset('val')
    
    # 2. Model Oluşturma
    print("🏗️ Model Oluşturuluyor...")
    model = build_model()
    model.summary()
    
    # 3. Geri Çağırma Fonksiyonları (Callbacks)
    if not os.path.exists(MODEL_SAVE_PATH):
        os.makedirs(MODEL_SAVE_PATH)
        
    callbacks = [
        # En iyi modeli kaydet
        tf.keras.callbacks.ModelCheckpoint(
            filepath=os.path.join(MODEL_SAVE_PATH, 'best_model.keras'),
            save_best_only=True,
            monitor='val_auc', # Dengesiz verilerde AUC daha iyi bir metriktir
            mode='max',
            verbose=1
        ),
        # İyileşme durursa eğitimi erken bitir
        tf.keras.callbacks.EarlyStopping(
            monitor='val_auc',
            patience=5, # Sabır süresini artırdık
            restore_best_weights=True,
            mode='max',
            verbose=1
        ),
        # Öğrenme oranını dinamik olarak düşür
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor='val_auc',
            factor=0.2,
            patience=3,
            min_lr=1e-6,
            mode='max',
            verbose=1
        )
    ]
    
    # 4. Eğitim
    print(f"🔥 Eğitim Başlıyor ({EPOCHS} Epoch)...")
    history = model.fit(
        train_ds,
        epochs=EPOCHS,
        steps_per_epoch=steps_per_epoch,
        validation_data=val_ds,
        callbacks=callbacks
    )
    
    print("✅ Eğitim Tamamlandı.")
    
    # Son modeli de her ihtimale karşı kaydet
    final_path = os.path.join(MODEL_SAVE_PATH, 'final_model.keras')
    model.save(final_path)
    print(f"💾 Final model kaydedildi: {final_path}")
    
    # 5. Otomatik Değerlendirme
    print("\n🔎 Eğitim sonrası değerlendirme başlatılıyor...")
    evaluate_model()

if __name__ == "__main__":
    train()
