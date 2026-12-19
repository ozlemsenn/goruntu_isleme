import time
import cv2
import numpy as np
from PIL import Image
import os
import pytesseract
if os.name == "nt":   # sadece Windows'ta: Tesseract'ın kurulu olduğu yer
    pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
import easyocr
from transformers import TrOCRProcessor, VisionEncoderDecoderModel
from jiwer import cer
import torch

# GPU kontrolü
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Kullanılan donanım: {device}")

# Modelleri Yükle (İlk çalıştırmada TrOCR ve EasyOCR ağırlıkları indirilir)
print("EasyOCR yükleniyor...")
reader_easy = easyocr.Reader(['en'], gpu=(device == "cuda"))

print("TrOCR (Microsoft el yazısı modeli) yükleniyor...")
processor_trocr = TrOCRProcessor.from_pretrained('microsoft/trocr-base-handwritten')
model_trocr = VisionEncoderDecoderModel.from_pretrained('microsoft/trocr-base-handwritten').to(device)

def ocr_oku_tek_kelime(img_input):
    """
    Girdi olarak OpenCV (numpy array) veya PIL Image alır.
    3 modelin çıktısını ve okuma sürelerini (saniye) döndürür.
    """
    # Girdiyi standartlaştır (OpenCV BGR -> RGB PIL ve RGB Numpy)
    if isinstance(img_input, np.ndarray):
        if len(img_input.shape) == 2:  # Gri tonlamalıysa
            img_rgb = cv2.cvtColor(img_input, cv2.COLOR_GRAY2RGB)
        else:
            img_rgb = cv2.cvtColor(img_input, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(img_rgb)
    else:
        pil_img = img_input.convert("RGB")
        img_rgb = np.array(pil_img)

    sonuclar = {}

    # 1. Tesseract (--psm 8: tek kelime modu)
    t0 = time.time()
    text_tess = pytesseract.image_to_string(pil_img, config='--psm 8').strip()
    sonuclar['Tesseract'] = {'metin': text_tess, 'sure': time.time() - t0}

    # 2. EasyOCR
    t0 = time.time()
    img_gri = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    res_easy = reader_easy.recognize(img_gri, detail=0)
    text_easy = " ".join(res_easy).strip()
    sonuclar['EasyOCR'] = {'metin': text_easy, 'sure': time.time() - t0}

    # 3. TrOCR
    t0 = time.time()
    pixel_values = processor_trocr(images=pil_img, return_tensors="pt").pixel_values.to(device)
    generated_ids = model_trocr.generate(pixel_values, max_new_tokens=20)
    text_trocr = processor_trocr.batch_decode(generated_ids, skip_special_tokens=True)[0].strip()
    sonuclar['TrOCR'] = {'metin': text_trocr, 'sure': time.time() - t0}

    return sonuclar

def temizle(metin):
    # Büyük/küçük harf ve baştaki/sondaki noktalama farklarını temizle
    return metin.lower().strip(".,!?;:\"'-|_— ")

def metrikleri_hesapla(gercek_kelimeler, tahmin_kelimeler):
    """
    Gerçek kelime listesi ile tahmin listesini kıyaslayıp
    Kelime Doğruluğu (%) ve Ortalama CER (%) döndürür.
    """
    dogru_sayisi = 0
    toplam_cer = 0.0
    n = len(gercek_kelimeler)

    for gercek, tahmin in zip(gercek_kelimeler, tahmin_kelimeler):
        g_temiz = temizle(gercek)
        t_temiz = temizle(tahmin)

        if g_temiz == t_temiz:
            dogru_sayisi += 1

        if len(g_temiz) > 0:
            toplam_cer += cer(g_temiz, t_temiz)

    kelime_dogrulugu = (dogru_sayisi / n) * 100
    ortalama_cer = (toplam_cer / n) * 100
    return kelime_dogrulugu, ortalama_cer

OCR_ADLARI = ['Tesseract', 'EasyOCR', 'TrOCR']
print("Tüm fonksiyonlar hazır!")
