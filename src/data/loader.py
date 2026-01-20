import pandas as pd
import tensorflow as tf
import os
from sklearn.model_selection import train_test_split
from src.utils.config import CSV_PATH, IMAGES_DIR, BATCH_SIZE, IMG_SIZE, SEED, CLASS_NAMES

class DataLoader:
    def __init__(self):
        self.df = None
        self.train_df = None
        self.val_df = None
        self.test_df = None

    def load_metadata(self):
        """
        CSV dosyasını yükler ve dosya yollarını hazırlar.
        """
        if not os.path.exists(CSV_PATH):
            raise FileNotFoundError(f"CSV dosyası bulunamadı: {CSV_PATH}")
        
        self.df = pd.read_csv(CSV_PATH)
        # Görüntü kimliklerine .jpg uzantısı ekle
        self.df['image_path'] = self.df['image'].apply(lambda x: os.path.join(IMAGES_DIR, x + ".jpg"))
        
        # Etiketlerin doğruluğunu sağla
        self.df['label'] = self.df[CLASS_NAMES].values.tolist()
        
        print(f"{len(self.df)} örnek içeren meta veriler yüklendi.")
        return self.df

    def split_data(self, val_size=0.15, test_size=0.15):
        """
        Veriyi eğitim, doğrulama ve test setlerine ayırır.
        """
        if self.df is None:
            self.load_metadata()

        # Önce Test setini ayır
        train_val, test = train_test_split(self.df, test_size=test_size, random_state=SEED, shuffle=True)
        # Kalan kısımdan Doğrulama (Validation) setini ayır
        train, val = train_test_split(train_val, test_size=val_size / (1 - test_size), random_state=SEED, shuffle=True)

        self.train_df = train
        self.val_df = val
        self.test_df = test

        print(f"Veri Ayrımı: Eğitim ({len(train)}), Doğrulama ({len(val)}), Test ({len(test)})")

    def get_dataset(self, split='train'):
        """
        Veri çerçevesinden (DataFrame) bir tf.data.Dataset oluşturur.
        """
        if split == 'train':
            data = self.train_df
        elif split == 'val':
            data = self.val_df
        else:
            data = self.test_df

        if data is None:
            raise ValueError("Veri henüz ayrılmadı. Lütfen önce split_data() metodunu çağırın.")

        # Dosya yollarını ve etiketleri al
        paths = data['image_path'].values
        labels = data['label'].values.tolist() # Liste listesine çevir

        dataset = tf.data.Dataset.from_tensor_slices((paths, labels))
        
        # Optimizasyon: Paralel yükleme ve ön getirme (prefetching)
        from src.data.preprocessing import preprocess_image
        
        # Ön işlemeyi haritala (map)
        dataset = dataset.map(lambda x, y: preprocess_image(x, y, IMG_SIZE), num_parallel_calls=tf.data.AUTOTUNE)

        if split == 'train':
            dataset = dataset.shuffle(buffer_size=1000)
            dataset = dataset.batch(BATCH_SIZE)
        else:
            dataset = dataset.batch(BATCH_SIZE)

        dataset = dataset.prefetch(buffer_size=tf.data.AUTOTUNE)
        return dataset

    def get_balanced_train_dataset(self):
        """
        Eğitim için sınıf dengesizliğini gideren (Oversampling) özel yükleyici.
        Her sınıftan eşit oranda örneklem alarak (Resampling) veri setini dengeler.
        Bu yöntem 'Imbalanced Data' sorunu için en profesyonel çözümlerden biridir.
        """
        if self.train_df is None:
            raise ValueError("Veri henüz ayrılmadı.")

        from src.data.preprocessing import preprocess_image
        
        datasets = []
        # Her sınıf için ayrı bir dataset oluştur
        for class_name in CLASS_NAMES:
            # İlgili sınıfın örneklerini filtrele (One-hot encoding olduğu için sütun ismiyle filtreliyoruz)
            class_df = self.train_df[self.train_df[class_name] == 1]
            
            if len(class_df) == 0:
                print(f"Uyarı: {class_name} sınıfı için eğitim verisi bulunamadı!")
                continue
                
            paths = class_df['image_path'].values
            labels = class_df['label'].values.tolist()
            
            ds = tf.data.Dataset.from_tensor_slices((paths, labels))
            ds = ds.map(lambda x, y: preprocess_image(x, y, IMG_SIZE), num_parallel_calls=tf.data.AUTOTUNE)
            
            # Her sınıfı kendi içinde karıştır ve sonsuz tekrarla (Repeat)
            ds = ds.shuffle(buffer_size=len(class_df)).repeat()
            datasets.append(ds)
            
        # Tüm datasetlerden eşit ağırlıkla örneklem al (Resampling)
        # Bu sayede her batch içinde her sınıftan eşit sayıda örnek olması hedeflenir.
        balanced_ds = tf.data.Dataset.sample_from_datasets(
            datasets,
            weights=[1.0/len(datasets)] * len(datasets), # Eşit ağırlık
            stop_on_empty_dataset=False
        )
        
        balanced_ds = balanced_ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
        
        # Sonsuz bir dataset olduğu için 'steps_per_epoch' değerini hesaplamamız lazım.
        # Toplam veri sayısını baz alabiliriz.
        steps_per_epoch = len(self.train_df) // BATCH_SIZE
        
        return balanced_ds, steps_per_epoch
