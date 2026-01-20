from fastapi import FastAPI, File, UploadFile, HTTPException
from contextlib import asynccontextmanager
import tensorflow as tf
import numpy as np
from src.utils.config import MODEL_SAVE_PATH, CLASS_NAMES
from src.data.preprocessing import prepare_image_for_prediction
import os

MODEL_PATH = os.path.join(MODEL_SAVE_PATH, 'best_model.keras')
model = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Uygulama ömrü boyunca çalışacak işlemler.
    Uygulama başlarken modeli yükler, kapanırken temizler.
    """
    global model
    if os.path.exists(MODEL_PATH):
        print(f"Model yükleniyor: {MODEL_PATH}...")
        model = tf.keras.models.load_model(MODEL_PATH)
        print("✅ Model başarıyla yüklendi.")
    else:
        print("⚠️ Uyarı: Model dosyası bulunamadı. Tahmin endpoint'i çalışmayacaktır.")
    yield
    # Kapanış işlemleri (Gerekirse)
    model = None

app = FastAPI(title="Cilt Lezyonu Sınıflandırma API", lifespan=lifespan)

@app.get("/")
async def root():
    """
    API'nin çalışıp çalışmadığını kontrol eden kök endpoint.
    """
    return {"message": "Cilt Lezyonu Sınıflandırma API'si çalışıyor."}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    """
    Görüntü yükleyerek tahmin alma endpoint'i.
    """
    global model
    if model is None:
        raise HTTPException(status_code=503, detail="Model henüz yüklenmedi.")
    
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Yüklenen dosya bir resim değil.")
    
    try:
        # Dosya içeriğini oku
        contents = await file.read()
        
        # Görüntüyü modele hazır hale getir
        processed_image = prepare_image_for_prediction(contents)
        
        # Tahmin yap
        predictions = model.predict(processed_image)
        
        # Sonuçları işle
        # Model çıkışı softmax olduğu için direkt olasılıkları kullanıyoruz
        confidence = np.max(predictions[0]) # En yüksek olasılık
        class_idx = np.argmax(predictions[0]) # En yüksek olasılığa sahip sınıfın indeksi
        predicted_class = CLASS_NAMES[class_idx] # Sınıf ismi
        
        return {
            "filename": file.filename,
            "prediction": predicted_class,
            "confidence": float(confidence),
            "all_scores": {k: float(v) for k, v in zip(CLASS_NAMES, predictions[0])}
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    # API'yi başlat
    uvicorn.run(app, host="0.0.0.0", port=8000)
