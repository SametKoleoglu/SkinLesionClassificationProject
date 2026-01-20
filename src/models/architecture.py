import tensorflow as tf
from tensorflow.keras import layers, models, applications
from src.utils.config import IMG_SIZE, NUM_CLASSES, LEARNING_RATE
from src.data.preprocessing import get_augmentation_layer

def build_model(input_shape=(224, 224, 3)):
    """
    Cilt lezyonu sınıflandırması için EfficientNetB0 tabanlı bir model oluşturur.
    Modelin içine veri artırma (augmentation) katmanlarını dahil eder.
    """
    inputs = layers.Input(shape=input_shape)
    
    # Veri Artırma (Sadece eğitim sırasında aktiftir)
    x = get_augmentation_layer()(inputs)
    
    # EfficientNetB0 Temeli
    # EfficientNetB0, ImageNet ağırlıklarıyla başlatılır.
    # include_top=False diyerek sınıflandırma katmanını dahil etmiyoruz.
    base_model = applications.EfficientNetB0(
        include_top=False,
        weights="imagenet",
        input_tensor=x
    )
    
    # Temel modeli dondur (Ağırlıkları güncellenmez)
    base_model.trainable = False
    
    # Üst katmanları yeniden oluştur
    x = base_model.output
    x = layers.GlobalAveragePooling2D()(x) # Özellik haritalarını vektöre indirge
    x = layers.BatchNormalization()(x)     # Normalizasyon
    x = layers.Dropout(0.3)(x)             # Aşırı öğrenmeyi (overfitting) önlemek için Dropout
    
    # Çıktı katmanı (Softmax aktivasyonu ile olasılık dağılımı)
    outputs = layers.Dense(NUM_CLASSES, activation="softmax", name="predictions")(x)
    
    model = models.Model(inputs=inputs, outputs=outputs, name="CiltLezyonuSiniflandirici")
    
    # Derleme (Compilation)
    optimizer = tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE)
    
    # Label Smoothing: Aşırı güveni (overconfidence) önler ve genellemeyi artırır.
    # Profesyonel modellerde standart bir tekniktir.
    loss = tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.1)
    
    model.compile(
        optimizer=optimizer,
        loss=loss,
        metrics=["accuracy", tf.keras.metrics.AUC(name="auc")]
    )
    
    return model
