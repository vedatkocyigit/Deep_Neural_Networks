"""
============================================================
  Derin Sinir Ağları - Ödev 1
  CIFAR-10 Veri Seti Üzerinde k-NN Sınıflandırıcısı
  Algoritma: k-En Yakın Komşu (k-Nearest Neighbors)
============================================================

Veri Seti: CIFAR-10
  - 10 sınıf: uçak, araba, kuş, kedi, geyik, köpek, kurbağa, at, gemi, kamyon
  - 60.000 adet 32x32 renkli görüntü (50.000 eğitim + 10.000 test)
  - Her görüntü: 32 x 32 x 3 = 3072 piksel değeri

Mesafe Metrikleri:
  - L1 (Manhattan):  d = Σ |x_i - y_i|
  - L2 (Öklid):      d = √(Σ (x_i - y_i)²)

Kurulum:
  pip install numpy
  CIFAR-10 verisini https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz
  adresinden indirip betiğin bulunduğu dizine çıkartın.
  Beklenen klasör: ./cifar-10-batches-py/
"""

import pickle
import numpy as np
import os

# ============================================================
# BÖLÜM 1: VERİ YÜKLEME
# ============================================================

CIFAR10_KLASORU = "./cifar-10-batches-py"

print("=" * 60)
print("  Derin Sinir Ağları — Ödev 1")
print("  CIFAR-10 k-NN Sınıflandırıcısı")
print("=" * 60)

print(f"\n[1/4] Veri yükleniyor: '{CIFAR10_KLASORU}' ...")

egitim_verileri_listesi = []
egitim_etiketleri_listesi = []

# 5 eğitim batch dosyasını oku
for i in range(1, 6):
    dosya_yolu = os.path.join(CIFAR10_KLASORU, f"data_batch_{i}")
    with open(dosya_yolu, 'rb') as f:
        batch = pickle.load(f, encoding='bytes')
    egitim_verileri_listesi.append(batch[b'data'])
    egitim_etiketleri_listesi += batch[b'labels']

# Test batch dosyasını oku
test_dosyasi = os.path.join(CIFAR10_KLASORU, "test_batch")
with open(test_dosyasi, 'rb') as f:
    test_batch = pickle.load(f, encoding='bytes')

# Numpy dizilerine dönüştür
X_egitim = np.concatenate(egitim_verileri_listesi, axis=0)  # (50000, 3072)
y_egitim = np.array(egitim_etiketleri_listesi)              # (50000,)
X_test   = test_batch[b'data']                              # (10000, 3072)
y_test   = np.array(test_batch[b'labels'])                  # (10000,)

print(f"      Eğitim seti  : {X_egitim.shape[0]} görüntü  ({X_egitim.shape[1]} özellik)")
print(f"      Test seti    : {X_test.shape[0]} görüntü  ({X_test.shape[1]} özellik)")

# CIFAR-10 sınıf isimleri
SINIF_ISIMLERI = {
    0: "Uçak", 1: "Araba",    2: "Kuş",     3: "Kedi",   4: "Geyik",
    5: "Köpek", 6: "Kurbağa", 7: "At",      8: "Gemi",   9: "Kamyon"
}

# ============================================================
# BÖLÜM 2: ÖN İŞLEME — NORMALİZASYON
# ============================================================

print("\n[2/4] Veri normalize ediliyor (piksel / 255) ...")

# uint8 [0-255] → float32 [0.0-1.0]
X_egitim = X_egitim.astype(np.float32) / 255.0
X_test   = X_test.astype(np.float32)   / 255.0

print("      Normalize tamamlandı. Değer aralığı: [0.0, 1.0]")

# ============================================================
# BÖLÜM 3: KULLANICI GİRİŞİ
# ============================================================

print("\n" + "-" * 60)
print("Mesafe Metriği Seçimi")
print("  1 → L1  Manhattan :  d = Σ |x_i - y_i|")
print("  2 → L2  Öklid     :  d = √(Σ (x_i - y_i)²)")

while True:
    metrik_secim = input("Seçiminizi girin (1 veya 2): ").strip()
    if metrik_secim == '1':
        metrik = 'L1'
        break
    elif metrik_secim == '2':
        metrik = 'L2'
        break
    else:
        print("  ! Lütfen yalnızca 1 veya 2 girin.")

print(f"  → {metrik} mesafesi seçildi.")

print("\n" + "-" * 60)
while True:
    try:
        k = int(input("k değerini girin (örn: 1, 3, 5 ...): ").strip())
        if k < 1:
            print("  ! k en az 1 olmalıdır.")
        elif k > X_egitim.shape[0]:
            print(f"  ! k, eğitim seti boyutundan ({X_egitim.shape[0]}) büyük olamaz.")
        else:
            break
    except ValueError:
        print("  ! Lütfen geçerli bir tam sayı girin.")

print(f"  → k = {k} seçildi.")

# ============================================================
# BÖLÜM 4: DEMO — TEK GÖRÜNTÜ SINIFLANDIRMA
# ============================================================

print("\n" + "-" * 60)
print("[3/4] Demo: Test setinden 1 görüntü sınıflandırılıyor ...")

demo_indeks   = 0
demo_goruntu  = X_test[demo_indeks]     # (3072,)
gercek_etiket = y_test[demo_indeks]

# --- Mesafe hesaplama ---
if metrik == 'L1':
    # L1: her boyuttaki mutlak farkların toplamı
    farklar   = X_egitim - demo_goruntu     # (50000, 3072)
    mutlak    = np.abs(farklar)             # (50000, 3072)
    mesafeler = np.sum(mutlak, axis=1)      # (50000,)
else:
    # L2: her boyuttaki kare farkların toplamının karekökü
    farklar   = X_egitim - demo_goruntu     # (50000, 3072)
    kareler   = farklar ** 2                # (50000, 3072)
    toplam    = np.sum(kareler, axis=1)     # (50000,)
    mesafeler = np.sqrt(toplam)             # (50000,)

# En yakın k komşuyu bul
sirali_indeksler = np.argsort(mesafeler)    # küçükten büyüğe sıralı tüm indeksler
en_yakin_k       = sirali_indeksler[:k]     # ilk k komşunun indeksleri
komsu_etiketler  = y_egitim[en_yakin_k]    # k komşunun sınıf etiketleri
komsu_mesafeler  = mesafeler[en_yakin_k]   # k komşunun mesafeleri

# Çoğunluk oyu: hangi sınıf en çok tekrar ediyor?
oy_sayisi = np.bincount(komsu_etiketler, minlength=10)  # (10,) her sınıfın oyu
tahmin    = int(np.argmax(oy_sayisi))                   # en çok oy alan sınıf

print(f"\n  Test Görüntüsü  #{demo_indeks}")
print(f"  Gerçek Sınıf    : {SINIF_ISIMLERI[gercek_etiket]} (indeks {gercek_etiket})")
print(f"  Tahmin          : {SINIF_ISIMLERI[tahmin]} (indeks {tahmin})")
print(f"  Sonuç           : {'✓ DOĞRU' if tahmin == gercek_etiket else '✗ YANLIŞ'}")
print(f"\n  En yakın {k} komşu sınıfları : {[SINIF_ISIMLERI[e] for e in komsu_etiketler]}")
print(f"  {metrik} Mesafeleri            : {np.round(komsu_mesafeler, 4)}")

# ============================================================
# BÖLÜM 5: TEST SETİ DEĞERLENDİRMESİ (İlk 500 örnek)
# ============================================================

print("\n" + "-" * 60)
TEST_BOYUTU = 500
print(f"[4/4] Doğruluk ölçülüyor — ilk {TEST_BOYUTU} test örneği ...")
print(f"      Metrik: {metrik}   |   k: {k}")
print(f"      (Bu adım birkaç dakika sürebilir...)\n")

tahminler = np.zeros(TEST_BOYUTU, dtype=int)

for i in range(TEST_BOYUTU):

    test_ornegi = X_test[i]   # (3072,)

    # Mesafe hesapla
    if metrik == 'L1':
        farklar_i   = X_egitim - test_ornegi
        mutlak_i    = np.abs(farklar_i)
        mesafeler_i = np.sum(mutlak_i, axis=1)
    else:
        farklar_i   = X_egitim - test_ornegi
        kareler_i   = farklar_i ** 2
        toplam_i    = np.sum(kareler_i, axis=1)
        mesafeler_i = np.sqrt(toplam_i)

    # k en yakın komşu
    sirali_i       = np.argsort(mesafeler_i)
    en_yakin_k_i   = sirali_i[:k]
    komsu_etiket_i = y_egitim[en_yakin_k_i]

    # Çoğunluk oyu
    oy_i        = np.bincount(komsu_etiket_i, minlength=10)
    tahminler[i] = int(np.argmax(oy_i))

    # İlerleme göstergesi (her 50 örnekte bir)
    if (i + 1) % 50 == 0:
        ara_dogru    = np.sum(tahminler[:i+1] == y_test[:i+1])
        ara_dogruluk = ara_dogru / (i + 1)
        print(f"      [{i+1:4d}/{TEST_BOYUTU}]  Anlık Doğruluk: %{ara_dogruluk*100:.2f}")

# Nihai doğruluk
dogru_sayi    = np.sum(tahminler == y_test[:TEST_BOYUTU])
son_dogruluk  = dogru_sayi / TEST_BOYUTU

print("\n" + "=" * 60)
print("  SONUÇ")
print(f"  Metrik          : {metrik}")
print(f"  k               : {k}")
print(f"  Test Örnekleri  : {TEST_BOYUTU}")
print(f"  Doğru Tahmin    : {dogru_sayi}")
print(f"  Doğruluk        : %{son_dogruluk * 100:.2f}")
print("=" * 60)
