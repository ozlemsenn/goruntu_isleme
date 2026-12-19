import os, glob, time, difflib
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image, ImageOps


DONDURME = {}   # yan dönük fotoğraf varsa: {"dosya.jpg": "sol"}

def goster(resimler, basliklar=None, sutun=4, boyut=4):
    # Birden fazla resmi yan yana gösterir
    satir = int(np.ceil(len(resimler) / sutun))
    plt.figure(figsize=(boyut * sutun, boyut * 0.8 * satir))
    for i, r in enumerate(resimler):
        plt.subplot(satir, sutun, i + 1)
        if r.ndim == 3:
            plt.imshow(cv2.cvtColor(r, cv2.COLOR_BGR2RGB))
        else:
            plt.imshow(r, cmap="gray")
        if basliklar: plt.title(basliklar[i])
        plt.axis("off")
    plt.tight_layout(); plt.show()

HEDEF = 2000   # fotoğrafın uzun kenarı bu boyuta küçültülür: her telefonda aynı ölçek

def gri_ton(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img

def boyutlandir(img):
    h, w = img.shape[:2]
    o = HEDEF / max(h, w)
    return cv2.resize(img, (round(w * o), round(h * o)), interpolation=cv2.INTER_AREA) if o < 1 else img

def fotograf_oku(yol, dondur=None):
    # Telefonun kaydettiği yönü (EXIF) uygular; gerekirse elle döndürür
    pil = ImageOps.exif_transpose(Image.open(yol)).convert("RGB")
    img = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
    if dondur == "sol":  img = cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    if dondur == "sag":  img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    if dondur == "ters": img = cv2.rotate(img, cv2.ROTATE_180)
    return boyutlandir(img)

def kagit_bul(img):
     
    gri = cv2.GaussianBlur(gri_ton(img), (9, 9), 0)
    h, w = gri.shape
    k = 4
    kucuk = cv2.resize(gri, (w // k, h // k))
    _, acik = cv2.threshold(kucuk, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    acik = cv2.morphologyEx(acik, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))   # masa dokusunu kopar
    acik = cv2.morphologyEx(acik, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))  # yazıyı doldur
    n, etiket, stats, _ = cv2.connectedComponentsWithStats(acik)
    if n > 1:
        en_buyuk = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        tek = np.uint8(etiket == en_buyuk) * 255
    else:
        tek = np.full_like(acik, 255)                        # kagıt bulunamadı: bütün resmi kagıt say
    konturlar, _ = cv2.findContours(tek, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    kontur = max(konturlar, key=cv2.contourArea) * k
    return kontur, (tek, k, kucuk)

def kagit_maskesi(img):
    '''Kâğıdın kapladığı bölge (gölgeli kısımlar dahil): en büyük açık bölgenin dışbükey zarfı.'''
    kontur, _ = kagit_bul(img)
    h, w = img.shape[:2]
    maske = np.zeros((h, w), np.uint8)
    cv2.drawContours(maske, [cv2.convexHull(kontur)], -1, 255, -1)
    pay = max(25, int(0.03 * min(h, w)))
    return cv2.erode(maske, np.ones((pay, pay), np.uint8))       # kenarlardan uzak dur

def yazi_maskesi(img):
    gri = gri_ton(img)
    # Kapama (önce genişletme sonra aşındırma) koyu ve ince yazıyı siler, sadece kâğıt ve gölge kalır
    arka = cv2.morphologyEx(gri, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (61, 61)))
    arka = cv2.medianBlur(arka, 31)
    fark = cv2.subtract(arka, gri)                           
    fark = cv2.GaussianBlur(fark, (3, 3), 0)
    maske = kagit_maskesi(img)
    if cv2.countNonZero(maske) < 100:
        maske[:] = 255                                       # maske boş kaldıysa bütün resme bak
    t, _ = cv2.threshold(fark[maske > 0].reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    yazi = np.uint8((fark > max(t * 0.7, 10)) & (maske > 0)) * 255
    # Kalın ve dolu koyu lekeler (spiral delikleri, gölge kenarları) yazı değildir:
    # açma işlemi ince yazı çizgilerini siler, sadece kalın lekeler kalır; onları çıkarıyoruz
    kalin = cv2.morphologyEx(yazi, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    yazi[cv2.dilate(kalin, np.ones((9, 9), np.uint8)) > 0] = 0
    return yazi

def kutulari_ele(img, yazi, kutular, harf_h, min_dolu=0.06, min_karsitlik=0.5, min_aydinlik=0.3, komsu_mesafe=5.0):
    '''Kelime olmayan kutuları üç ölçüte göre atar. Ölçütler, kutuların çoğunluğuna
    (yani gerçek kelimelere) göre görelidir; böylece farklı fotoğraflarda da çalışır.'''
    gri = gri_ton(img)
    ozellik = []
    for x, y, bw, bh in kutular:
        m = yazi[y:y + bh, x:x + bw] > 0
        g = gri[y:y + bh, x:x + bw]
        dolu = m.mean()                                        
        arka = g[~m].mean() if (~m).any() else 0               
        murekkep = g[m].mean() if m.any() else arka           
        karsitlik = (arka - murekkep) / max(arka, 1)            
        ozellik.append((dolu, karsitlik, arka))
    if len(ozellik) < 3:
        return kutular
    o = np.array(ozellik)
    k_ortanca, a_ortanca = np.median(o[:, 1]), np.median(o[:, 2])
    secilen, supheli = [], []
    for kutu, (dolu, karsitlik, arka) in zip(kutular, ozellik):
        if (dolu < min_dolu                          # çok az mürekkep: kâğıt kenarı gibi ince çizgi
                or karsitlik < min_karsitlik * k_ortanca   # zayıf karşıtlık: yırtık kenar, gölge sınırı
                or arka < min_aydinlik * a_ortanca):       # arka planı kâğıttan çok koyu: masa, laptop
            supheli.append((kutu, karsitlik, arka))
        else:
            secilen.append(kutu)

    # Kurtarma: şüpheli kutu kâğıdın üstündeyse (arka planı aydınlık, içinde gerçekten koyu
    # bir şey var) ve kabul edilmiş bir kelimeyle aynı satırdaysa büyük ihtimalle kelimedir
    # ("i", "a" gibi kısa kelimeler, soluk yazılmış kelimeler, bölünmüş kelime parçaları).
    def ayni_satirda_mi(a, b):
        ax, ay, aw, ah = a; bx, by, bw, bh = b
        dikey_ortak = min(ay + ah, by + bh) - max(ay, by)            # üst üste binen yükseklik
        yatay_bosluk = max(ax, bx) - min(ax + aw, bx + bw)           # aralarındaki boşluk
        # eğik satırlarda kelimeler biraz kayar, bu yüzden dörtte bir örtüşme yeter
        return dikey_ortak > 0.25 * min(ah, bh) and yatay_bosluk <= komsu_mesafe * harf_h
    kurtarilan = [kutu for kutu, karsitlik, arka in supheli
                  if arka >= min_aydinlik * a_ortanca              # masa / koyu zemin asla kurtarılmaz
                  and karsitlik >= 0.25 * k_ortanca                # içinde gerçekten koyu yazı olmalı
                  and any(ayni_satirda_mi(kutu, s) for s in secilen)]
    return secilen + kurtarilan

def kelimeleri_bul(img, ele=True):
    yazi = yazi_maskesi(img)
    # Çok küçük noktaları (gürültü) at
    n, etiket, stats, _ = cv2.connectedComponentsWithStats(yazi)
    # Tipik harf yüksekliği: yeterince büyük lekelerin yüksekliklerinin ortancası
    yukseklikler = [s[3] for s in stats[1:] if s[4] >= 40]
    harf_h = int(np.median(yukseklikler)) if yukseklikler else 30
    # Harf boyuna göre çok küçük lekeleri (toz, kareli kâğıdın kesik çizgileri) at.
    # Bunlar kalırsa şişirme sırasında kelimeleri birbirine bağlıyorlar.
    alanlar = stats[1:, cv2.CC_STAT_AREA]
    temiz = np.zeros_like(yazi)
    for i in np.where(alanlar >= max(12, 0.04 * harf_h * harf_h))[0] + 1:
        temiz[etiket == i] = 255
    yazi = temiz

    cekirdek = cv2.getStructuringElement(cv2.MORPH_RECT, (max(3, int(harf_h * 0.8)), max(3, int(harf_h * 1.0))))
    sisik = cv2.dilate(yazi, cekirdek)
    konturlar, _ = cv2.findContours(sisik, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    h, w = yazi.shape
    kutular = []
    for c in konturlar:
        x, y, bw, bh = cv2.boundingRect(c)
        if bh < harf_h * 0.6 or bw * bh < harf_h * harf_h * 0.8:
            continue
        if x <= 2 or y <= 2 or x + bw >= w - 2 or y + bh >= h - 2:
            continue
        if bh > harf_h * 4 and bw < harf_h * 2.5:
            continue                                         
        if bh > harf_h * 5:
            continue                                         
        murekkep = cv2.countNonZero(yazi[y:y + bh, x:x + bw])
        if murekkep < 0.15 * harf_h * harf_h:
            continue
        kutular.append((x, y, bw, bh))
    # Kelime olmayan kutuları ele (ele=False ile kapatılıp önce/sonra karşılaştırılabilir)
    if ele:
        kutular = kutulari_ele(img, yazi, kutular, harf_h)
    # Satırlara ayır: kutuların dikey merkezlerine göre grupla
    kutular.sort(key=lambda k: k[1] + k[3] / 2)
    satirlar, son = [], None
    for k in kutular:
        m = k[1] + k[3] / 2
        if son is None or m - son > harf_h * 1.5:
            satirlar.append([]);
        satirlar[-1].append(k); son = m
    kutular = [k for s in satirlar for k in sorted(s, key=lambda k: k[0])]
    return kutular, harf_h

def kelimeleri_kes(img, kutular, pay=10):
    h, w = img.shape[:2]
    return [img[max(0, y - pay):min(h, y + bh + pay), max(0, x - pay):min(w, x + bw + pay)]
            for x, y, bw, bh in kutular]


# Dosya doğrudan çalıştırılınca (python ozlemkod.py) aşağıdaki kontroller çalışır;
# başka bir dosyadan "from ozlemkod import kelimeleri_bul" yapılınca çalışmaz.
if __name__ == "__main__":
    fotolar = sorted(f for f in glob.glob("fotograflar/*") if f.lower().endswith((".jpg", ".jpeg", ".png")))
    print(len(fotolar), "fotoğraf bulundu:", [os.path.basename(f) for f in fotolar])

    # Her fotoğrafta bulunan kelimeleri kutuyla göster
    for yol in fotolar:
        img = fotograf_oku(yol, DONDURME.get(os.path.basename(yol)))
        kutular, harf_h = kelimeleri_bul(img)

        cizim = img.copy()
        for x, y, bw, bh in kutular:
            cv2.rectangle(cizim, (x, y), (x + bw, y + bh), (0, 0, 255), 4)
        print(os.path.basename(yol), "->", len(kutular), "kelime bulundu, harf yüksekliği:", harf_h)
        goster([cizim], sutun=1, boyut=10)

    # Kutu eleme deneyi: ele=False (eleme yok) ile ele=True (eleme var) karşılaştırması
    satirlar_ele = []
    for yol in fotolar:
        ad = os.path.basename(yol)
        txt = os.path.splitext(yol)[0] + ".txt"
        gercek = len(open(txt, encoding="utf-8").read().split()) if os.path.exists(txt) else None
        img = fotograf_oku(yol, DONDURME.get(ad))
        satirlar_ele.append(dict(fotograf=ad, gercek_kelime=gercek,
                                 elemesiz=len(kelimeleri_bul(img, ele=False)[0]),
                                 elemeli=len(kelimeleri_bul(img, ele=True)[0])))
    tablo_ele = pd.DataFrame(satirlar_ele).set_index("fotograf")
    print(tablo_ele)
    print("Toplam fazladan kutu (elemesiz -> elemeli):",
          int((tablo_ele.elemesiz - tablo_ele.gercek_kelime).clip(lower=0).sum()), "->",
          int((tablo_ele.elemeli - tablo_ele.gercek_kelime).clip(lower=0).sum()))
