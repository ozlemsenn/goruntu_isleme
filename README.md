# El Yazısı OCR: Ön İşlemenin Etkisi

BLM4142 Görüntü İşleme dersi dönem projesi · Bandırma Onyedi Eylül Üniversitesi · 2026–2027 Güz

**Araştırma sorusu:** Hangi görüntü işleme adımları, el yazısı kelimelerde OCR'ın doğru okuma oranını artırır?

Elle yazılmış İngilizce bir sayfanın fotoğrafı alınır, kelimeler bulunup kesilir, her kelime farklı ön işleme yöntemlerinden geçirilip hazır OCR programlarına okutulur ve sonuçlar doğru metinle karşılaştırılır.

```
Fotoğraf → [Kelime bulma ve kesme] → [Ön işleme, her kelimeye] → [OCR] → [Ölçüm]
```

## Ekip

| Üye | Görev | Dosya |
|---|---|---|
| Melisa Kerimoğlu | Ön işleme: 10 yöntem, perspektif düzeltme | `on_isleme.py` |
| Özlem Şen | Kelime bulma ve kesme, sistemin birleştirilmesi | `ozlemkod.py` |
| Edanur Eylence | OCR karşılaştırma ve ölçüm | `edanurkod.py` |

## Dosyalar

| Dosya | İçerik |
|---|---|
| `El_Yazisi_OCR.ipynb` | Bütün sistem ve deneyler (Google Colab); her bölümün başında yazarı belirtilmiştir |
| `on_isleme.py` | Ön işleme yöntemleri, fareyle köşe seçerek perspektif düzeltme, toplu çıktı kaydetme |
| `ozlemkod.py` | Kâğıt bulma, yazı maskesi, kelime bulma, kutu eleme ve kesme |
| `edanurkod.py` | Tesseract, EasyOCR ve TrOCR ile okuma; kelime doğruluğu ve CER |
| `fotograflar/` | Test fotoğrafları (`kisi_kosul.jpg`) ve cevap anahtarları (`kisi_kosul.txt`) |
| `on_isleme_ciktilari/` | Ön işleme yöntemlerinin örnek çıktıları |
| `sonuclar/` | Deney 1 ve Deney 2–3'ün bütün ölçümleri (CSV) |
| `rapor_gorselleri/` | Rapordaki tablolar (Word) ve şekiller |
| `sunum/` | Final sunumu (PowerPoint) |
| `requirements.txt` | Gerekli Python paketleri |

## Nasıl çalıştırılır?

**Bütün deneyler (önerilen):**

1. `El_Yazisi_OCR.ipynb` dosyasını [Google Colab](https://colab.research.google.com)'da açın (Dosya → Not defteri yükle → GitHub sekmesi → `melskrm/goruntu_isleme`).
2. Çalışma zamanı → Çalışma zamanı türünü değiştir → **T4 GPU**.
3. Hücreleri yukarıdan aşağı sırayla çalıştırın. Fotoğraflar GitHub'dan otomatik indirilir.

**Bilgisayarda tek tek:**

```
pip install -r requirements.txt
python on_isleme.py     # ön işleme çıktıları; eğik fotoğrafta köşeleri fareyle seçin
python ozlemkod.py      # bulunan kelime kutuları ve kutu eleme tablosu
```

Tesseract ayrıca kurulmalıdır (Windows'ta `C:\Program Files\Tesseract-OCR`).

## Yöntem

**Kelime bulma:** Kâğıt bölgesinin bulunması, arka plan çıkarma ile gölgeden bağımsız yazı maskesi, harf boyuna göre gürültü temizliği, yatay genişletme (dilation) ile harflerin kelimelere birleştirilmesi, kelime olmayan kutuların elenmesi ve okuma sırasına dizilmesi.

**Ön işleme (10 yöntem):** ham, gri, Otsu, uyarlamalı eşikleme, Gauss + Otsu, medyan + Otsu, histogram eşitleme + Otsu, CLAHE + Otsu, uyarlamalı + kapama, uyarlamalı + açma.

**OCR programları:** Tesseract, EasyOCR, TrOCR (`microsoft/trocr-base-handwritten`, hazır eğitilmiş, yeniden eğitilmedi).

**Ölçütler:** Kelime doğruluğu, kesinlik, karakter hata oranı (CER), okuma süresi.

## Veri

- **IAM Handwriting Database** (test kümesinden 1000 kelime), Hugging Face kopyası: `priyank-m/IAM_words_text_recognition`
- **Kendi fotoğraflarımız:** iyi ışık, gölgeli, eğik, karanlık ve kareli kâğıt koşullarında el yazısı sayfalar

## Sonuçlar

Ayrıntılı sonuçlar `sonuclar/` klasöründe (CSV) ve `rapor_gorselleri/` klasöründe (tablolar ve şekiller).

**Deney 1 – IAM, 1000 kelime (kelime doğruluğu, %)**

| OCR | Ham | Otsu | Gauss + Otsu | Histogram + Otsu |
|---|---|---|---|---|
| TrOCR | **58,2** | 37,7 | 40,1 | 6,0 |
| Tesseract | 10,7 | 10,8 | 11,0 | 2,8 |
| EasyOCR | 8,7 | 8,7 | 7,1 | 0,6 |

**Deney 2 – Kendi fotoğraflarımız, 9 sayfa (kelime doğruluğu, %)**

| OCR | Ham | Otsu | Gauss + Otsu | Histogram + Otsu |
|---|---|---|---|---|
| TrOCR | 53,3 | 62,9 | **63,3** | 1,7 |
| Tesseract | 29,8 | 37,2 | 41,0 | 4,1 |
| EasyOCR | 27,1 | 22,3 | 25,1 | 2,4 |

**Ana bulgu:** Ön işleme temiz taranmış yazıda (IAM) TrOCR'ın başarısını düşürüyor, telefon fotoğraflarında artırıyor. İyi ışıkta çekilmiş sayfalarda TrOCR kelimelerin %88–94'ünü doğru okudu. Kelime kutu elemesi fazladan kutuyu 77'den 33'e indirdi.

## Kaynaklar

- Marti, U.-V., Bunke, H. (2002). The IAM-database: an English sentence database for offline handwriting recognition. *International Journal on Document Analysis and Recognition*, 5, 39–46.
- Li, M. vd. (2023). TrOCR: Transformer-based Optical Character Recognition with Pre-trained Models. *AAAI*.
- Smith, R. (2007). An Overview of the Tesseract OCR Engine. *ICDAR*.
