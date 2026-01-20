import tensorflow as tf
from tensorflow.keras import layers
import numpy as np
from PIL import Image
import io

def get_augmentation_layer():
    """
    Veri artırma (augmentation) için sıralı (Sequential) bir model döndürür.
    Bu katmanlar, modelin genelleme yeteneğini artırmak için eğitim sırasında rastgele dönüşümler uygular.
    """
    data_augmentation = tf.keras.Sequential([
        layers.RandomFlip("horizontal_and_vertical"), # Yatay ve dikey çevirme
        layers.RandomRotation(0.2),                   # Rastgele döndürme
        layers.RandomZoom(0.2),                       # Rastgele yakınlaştırma
        layers.RandomContrast(0.2),                   # Rastgele kontrast ayarı
    ], name="data_augmentation")
    return data_augmentation

def preprocess_image(file_path, label, img_size=(224, 224)):
    """
    Dosya yolundan bir görüntüyü okur, kodunu çözer ve yeniden boyutlandırır.
    tf.data pipeline'ı içinde kullanılır.
    """
    img = tf.io.read_file(file_path)             # Dosyayı oku
    img = tf.image.decode_jpeg(img, channels=3)  # JPEG olarak decode et
    img = tf.image.resize(img, img_size)         # Yeniden boyutlandır
    img = tf.cast(img, tf.float32)               # Float32 tipine dönüştür
    return img, label

def prepare_image_for_prediction(image_bytes, img_size=(224, 224)):
    """
    Model tahmini için tek bir görüntüyü (bytes formatında) hazırlar.
    """
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB") # Görüntüyü aç ve RGB'ye çevir
    image = image.resize(img_size)                             # Yeniden boyutlandır
    img_array = tf.keras.preprocessing.image.img_to_array(image) # Numpy dizisine çevir
    img_array = tf.expand_dims(img_array, 0)                   # Batch boyutu ekle (1, 224, 224, 3)
    return img_array
