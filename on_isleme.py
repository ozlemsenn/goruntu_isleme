from pathlib import Path

import cv2
import numpy as np

def kose_sec(goruntu):
    yukseklik, genislik = goruntu.shape[:2]
    oran = min(900 / genislik, 700 / yukseklik, 1)
    onizleme = cv2.resize(
        goruntu, (round(genislik * oran), round(yukseklik * oran))
    )

    pencere = "Kose secimi | Enter: onayla | R: sifirla"
    noktalar = []

    def tikla(olay, x, y, bayraklar, veri):
        if olay == cv2.EVENT_LBUTTONDOWN and len(noktalar) < 4:
            noktalar.append((x, y))

    cv2.namedWindow(pencere)
    cv2.setMouseCallback(pencere, tikla)

    try:
        while True:
            ekran = onizleme.copy()
            for sira, (x, y) in enumerate(noktalar, start=1):
                cv2.circle(ekran, (x, y), 5, (0, 0, 255), -1)
                cv2.putText(
                    ekran, str(sira), (x + 8, y - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2
                )

            cv2.imshow(pencere, ekran)
            tus = cv2.waitKey(20) & 0xFF

            if tus in (10, 13) and len(noktalar) == 4:
                return [
                    (x * genislik / onizleme.shape[1],
                     y * yukseklik / onizleme.shape[0])
                    for x, y in noktalar
                ]

            if tus in (ord("r"), ord("R")):
                noktalar.clear()

            if tus == 27 or cv2.getWindowProperty(pencere, cv2.WND_PROP_VISIBLE) < 1:
                raise SystemExit("Köşe seçimi iptal edildi.")
    finally:
        cv2.destroyAllWindows()

def perspektif_duzelt(goruntu, koseler):
    kaynak = np.float32(koseler)
    sol_ust, sag_ust, sag_alt, sol_alt = kaynak

    genislik = round(max(
        np.linalg.norm(sag_ust - sol_ust),
        np.linalg.norm(sag_alt - sol_alt),
    ))
    yukseklik = round(max(
        np.linalg.norm(sol_alt - sol_ust),
        np.linalg.norm(sag_alt - sag_ust),
    ))

    hedef = np.float32([
        [0, 0],
        [genislik - 1, 0],
        [genislik - 1, yukseklik - 1],
        [0, yukseklik - 1],
    ])

    matris = cv2.getPerspectiveTransform(kaynak, hedef)
    return cv2.warpPerspective(goruntu, matris, (genislik, yukseklik))

def on_isle(goruntu, yontem="gri"):
    if yontem == "ham":
        return goruntu

    gri = cv2.cvtColor(goruntu, cv2.COLOR_BGR2GRAY)

    if yontem == "gri":
        return gri

    if yontem in ("uyarlamali", "uyarlamali_kapama", "uyarlamali_acma"):
        sonuc = cv2.adaptiveThreshold(
            gri, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY, 31, 10
        )

        if yontem == "uyarlamali":
            return sonuc

        yazi = cv2.bitwise_not(sonuc)
        cekirdek = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        islem = cv2.MORPH_CLOSE if yontem == "uyarlamali_kapama" else cv2.MORPH_OPEN
        yazi = cv2.morphologyEx(yazi, islem, cekirdek)
        return cv2.bitwise_not(yazi)

    if yontem == "gauss_otsu":
        gri = cv2.GaussianBlur(gri, (5, 5), 0)
    elif yontem == "medyan_otsu":
        gri = cv2.medianBlur(gri, 5)
    elif yontem == "histogram_otsu":
        gri = cv2.equalizeHist(gri)
    elif yontem == "clahe_otsu":
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        gri = clahe.apply(gri)
    elif yontem != "otsu":
        raise ValueError(f"Bilinmeyen yöntem: {yontem}")

    _, sonuc = cv2.threshold(
        gri, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU
    )
    return sonuc


if __name__ == "__main__":
    proje_klasoru = Path(__file__).resolve().parent
    fotograf_klasoru = proje_klasoru / "fotograflar"
    cikti_klasoru = proje_klasoru / "on_isleme_ciktilari"
    cikti_klasoru.mkdir(exist_ok=True)
    

    for dosya in sorted(fotograf_klasoru.iterdir()):
        if not dosya.is_file() or dosya.suffix.lower() not in {
            ".jpg", ".jpeg", ".png"
        }:
            continue

        goruntu = cv2.imread(str(dosya))
        if goruntu is None:
            print(f"Fotoğraf okunamadı: {dosya.name}")
            continue

        if dosya.stem.lower() == "a_egik":
            koseler = kose_sec(goruntu)
            duzeltilmis = perspektif_duzelt(goruntu, koseler)
            sonuc = on_isle(duzeltilmis, "uyarlamali")
            cikti = cikti_klasoru / f"{dosya.name}_perspektif_uyarlamali.png"

            if not cv2.imwrite(str(cikti), sonuc):
                raise OSError(f"Görüntü kaydedilemedi: {cikti}")

            print(f"Kaydedildi: {cikti.name}")

        for yontem in ( "gri", "otsu", "uyarlamali",
            "gauss_otsu", "medyan_otsu",
            "histogram_otsu", "clahe_otsu","uyarlamali_kapama","uyarlamali_acma"):
            
            sonuc = on_isle(goruntu, yontem)
            cikti = cikti_klasoru / f"{dosya.name}_{yontem}.png"

            if not cv2.imwrite(str(cikti), sonuc):
                raise OSError(f"Görüntü kaydedilemedi: {cikti}")

            print(f"Kaydedildi: {cikti.name}")
