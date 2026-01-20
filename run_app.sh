#!/bin/bash
# Sanal ortamı aktif et
source venv/bin/activate

# Arka planda API'yi başlat (Logları api.log dosyasına yaz)
echo "🚀 API Başlatılıyor..."
PYTHONPATH=. nohup uvicorn src.api.main:app --host 0.0.0.0 --port 8000 > api.log 2>&1 &
API_PID=$!

# API'nin ayağa kalkması için biraz bekle
echo "⏳ API'nin hazır olması bekleniyor..."
sleep 5

# Streamlit uygulamasını başlat
echo "🎨 Streamlit Arayüzü Başlatılıyor..."
streamlit run src/ui/app.py --server.port 8501

# Streamlit kapandığında API'yi de kapat
kill $API_PID
