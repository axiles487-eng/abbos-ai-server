# Mustaqil PyTorch AI Yordamchi Loyihasi (Veb & Terminal)

Bu loyiha hech qanday tashqi API (OpenAI, Gemini va h.k.) ishlatmasdan, **Python va PyTorch** yordamida noldan qurilgan sun'iy intellekt yordamchisidir.

## Loyiha Tarkibi
1. **`dataset.json`**: 20+ ta turli toifadagi (salomlashish, vaqt, fayllar, matematika, hazil, yordam) o'zbekcha namunalar bazasi.
2. **`train.py`**: Lug'at tuzib, PyTorch neyron tarmog'ini o'qitadigan va `model.pth` ni saqlaydigan skript.
3. **`main.py`**: Terminal orqali suhbatlashish va harakatlarni bajarish skripti.
4. **`api.py`**: FastAPI orqali yaratilgan lokal veb-server.
5. **`index.html`**: Tailwind CSS dizaynidagi zamonaviy veb-chat interfeysi.

## Ishga Tushirish Qo'llanmasi

1. **Kutubxonalarni o'rnatish**:
   ```bash
   pip install torch fastapi uvicorn
   ```

2. **Modelni o'qitish (avtomatik ham ishlaydi)**:
   ```bash
   python train.py
   ```

3. **Terminalda suhbatlashish**:
   ```bash
   python main.py
   ```

4. **Lokal Veb-Serverni Ishga Tushirish**:
   ```bash
   uvicorn api:app --reload --port 8000
   ```
   Brauzerda `http://localhost:8000` manzilini oching va AI bilan suhbatlashing!
