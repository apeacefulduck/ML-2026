# Akademik Sunum ve Deney Raporu — Şerit Takibi CNN

**Proje:** Otonom RC Araç (Kocaeli Üniversitesi, Makine Öğrenmesi, 2026–2027 Güz)  
**Amaç:** Sunum ve dönem sonu raporu için veri seti istatistiklerini, `train / val / test` dağılımlarını, sıfırdan eğitilen model mimarisini, eğitim eğrilerini ve test metriklerini tek yerde, doğrulanmış sayılarla tutmak.

> **Kural:** Bu dosyaya yalnızca gerçek çalıştırılmış deneylerden ölçülen sonuçlar yazılır; tahmin veya varsayım eklenmez.

---

## 1. Pilot Veri Seti Özeti (Doğrulandı — 29 Kasım 2026)

- **Kaynak:** Demo araç kamerası (`1280×720`, `.jpg`)
- **Toplam oturum (session) sayısı:** 13
- **Toplam ham kare:** 458
- **Kullanılabilir (`ok`) kare:** 340 (%74.2)
- **Elenen (`skip`) kare:** 118 (%25.8) — *Eleme nedenleri: pist içine kablo girmesi, keskin viraj kenarında şerit geometrisinin kaybolması.*
- **Etiket tanımı:** Görüntü başına aracın izlemesi gereken hedef nokta `(x, y)` piksel koordinatı (eğitimde `0.0 – 1.0` arasına normalize edilir).
- **Hedef koordinat dağılımı (`ok` kareler, `1280×720`):**
  - `x` aralığı: `12 – 946` px (ortalama: `432.3` px)
  - `y` aralığı: `181 – 694` px (ortalama: `415.8` px, yaklaşık `%57.8` yükseklik)

### Oturum Bazlı Ham Veri Dağılımı

| Oturum | `ok` | `skip` | Toplam |
|---|---:|---:|---:|
| `sagdan` | 18 | 11 | 29 |
| `session_20261129_011134_411806` | 57 | 27 | 84 |
| `session_20261129_011226_227004` | 30 | 14 | 44 |
| `session_20261129_011254_067547` | 31 | 11 | 42 |
| `session_20261129_011347_545424` | 29 | 1 | 30 |
| `session_20261129_011410_505457` | 29 | 4 | 33 |
| `session_20261129_011441_551083` | 35 | 1 | 36 |
| `session_20261129_011639_395913` | 28 | 11 | 39 |
| `session_20261129_011706_389454` | 20 | 0 | 20 |
| `session_20261129_011732_194202` | 13 | 9 | 22 |
| `session_20261129_012040_718698` | 26 | 6 | 32 |
| `session_20261129_012115_743653` | 16 | 6 | 22 |
| `session_20261129_012132_165139` | 8 | 17 | 25 |
| **Toplam** | **340** | **118** | **458** |

---

## 2. Oturum Bazlı Bölme (`Grouped Train / Val / Test Split`)

*Not: Ardışık video kareleri yüksek korelasyonlu olduğu için veri sızıntısını (data leakage) önlemek amacıyla bölme kare bazlı değil, oturum (`session_id`) bazlı yapılmıştır (`ml/lane/split.py`, `seed=42`).*

| Bölüm | Oturum Sayısı | Kare Sayısı | Oran | Oturumlar |
|---|---:|---:|---:|---|
| **Train** | 8 | 226 | %66.5 | `sagdan`, `011134`, `011254`, `011347`, `011410`, `011706`, `012040`, `012115` |
| **Validation** | 3 | 56 | %16.5 | `011441`, `011732`, `012132` |
| **Test** | 2 | 58 | %17.1 | `011226`, `011639` |
| **Toplam** | **13** | **340** | **%100.0** | — |

---

## 3. Deney Günlüğü (Model, Hiperparametreler ve Sonuçlar)

### Deney 1 — Pilot Baseline CNN (Tamamlandı — 29 Kasım 2026)
- **Ön işleme & Giriş boyutu:** Üstten `%15` kırpma (`crop_top_frac=0.15`), `160×90` RGB tensör (`[0, 1]`)
- **Mimari (sıfırdan, pretrained ağırlık yok):** `LaneCNN` — 4×(`Conv2d + BatchNorm2d + ReLU + MaxPool2d`) + `AdaptiveAvgPool2d((3, 5))` + `Linear(960→128) + ReLU + Dropout(0.2) + Linear(128→2)`
- **Parametre sayısı:** `175,406`
- **Eğitim ayarları:** `SmoothL1Loss(beta=0.05)`, `AdamW(lr=0.001, weight_decay=1e-4)`, `ReduceLROnPlateau`, `batch_size=16`, `epochs=50`, `seed=42`, cihaz: `cpu`
- **Veri artırma (yalnız Train):** Yatay çevirme (`p=0.5`, `x → 1-x`), parlaklık/kontrast (`p=0.7`), hafif Gaussian blur (`p=0.2`)
- **En iyi doğrulama (Val) sonucu:** Epoch `15` — `best_val_loss = 0.026046`
- **Test Seti Metrikleri (`58` görülmemiş kare, `1280×720` piksel uzayı, `test_loss = 0.035599`):**
  - `x` MAE: **`65.75` px** (`%5.1` genişlik)
  - `y` MAE: **`38.16` px** (`%5.3` yükseklik)
  - 2D Öklid Hatası — Ortalama: **`80.00` px** | Medyan: **`58.69` px** | P90: **`156.49` px** | RMSE: **`99.57` px**
- **Görsel / Niteliksel Hata Analizi:**
  - Loss grafiği: `experiments/lane_baseline/loss_curve.png` (Train ve Val birlikte düşüyor, belirgin overfitting yok).
  - Test overlay örnekleri: `experiments/lane_baseline/test_overlays/`
  - Düz yol ve hafif virajlarda (`test_00`: `38.5 px`, `test_06`: `37.1 px`, `test_14`: `48.4 px`) tahminler şerit merkezine çok yakın.
  - En yüksek hatalar (`test_09`: `228.3 px`, `test_15`: `251.8 px`) keskin sol viraj uçlarında görülüyor; model sola dönmesi gerektiğini yakalıyor ancak merkezden yeterince uzağa (sol uca) açılmıyor.
- **Checkpoint & Kayıtlar:** `checkpoints/lane_baseline_best.pt`, `experiments/lane_baseline/metrics.json`, `experiments/lane_baseline/history.json`

### Deney 2 — Çözünürlük Artışı Ablation (`224×128`, `80 epoch`) (Tamamlandı — 29 Kasım 2026)
- **Değişiklik (Deney 1'e kıyasla):** Giriş boyutu `160×90` → **`224×128`**, `epochs=80` (aynı split, aynı `LaneCNN` mimarisi, `175,406` parametre, `seed=42`).
- **En iyi doğrulama (Val) sonucu:** Epoch `19` — `best_val_loss = 0.025358`
- **Test Seti Metrikleri (`58` görülmemiş kare, `1280×720` piksel uzayı, `test_loss = 0.025894`):**
  - `x` MAE: **`39.28` px** (`%3.1` genişlik)
  - `y` MAE: **`24.75` px** (`%3.4` yükseklik)
  - 2D Öklid Hatası — Ortalama: **`51.24` px** | Medyan: **`37.20` px** | P90: **`113.69` px** | RMSE: **`69.76` px**
- **Görsel Karşılaştırma:**
  - `test_00`: `38.5 px` → **`25.1 px`**
  - `test_09` (sert viraj): `228.3 px` → **`167.7 px`**
  - `test_15` (sert viraj): `251.8 px` → **`107.2 px`**
- **Checkpoint & Kayıtlar:** `checkpoints/lane_exp2_224x128_best.pt`, `experiments/lane_exp2_224x128/metrics.json`, `experiments/lane_exp2_224x128/loss_curve.png`

### Deney 1 vs Deney 2 Karşılaştırma Tablosu (Test Seti — 58 Kare)

| Metrik | Deney 1 (`160×90`) | Deney 2 (`224×128`) | İyileşme |
|---|---:|---:|---:|
| `x` MAE (px) | 65.75 | **39.28** | **%40.3 ↓** |
| `y` MAE (px) | 38.16 | **24.75** | **%35.1 ↓** |
| 2D Öklid Ortalama (px) | 80.00 | **51.24** | **%36.0 ↓** |
| 2D Öklid Medyan (px) | 58.69 | **37.20** | **%36.6 ↓** |
| 2D Öklid P90 (px) | 156.49 | **113.69** | **%27.4 ↓** |
| 2D Öklid RMSE (px) | 99.57 | **69.76** | **%29.9 ↓** |

### Deney 3 — Genişletilmiş Veri Seti (`969` ham → `674 ok`, `224×128`, `80 epoch`) (29 Kasım 2026)
- **Veri Seti & Split (`ml/lane/split.py`, `seed=42`):**
  - **Train:** 18 oturum, `426` kare (%63.2) — düşük ışık (`dusuk_isik_*`), karşı yön ve viraj oturumları dahil.
  - **Val:** 4 oturum, `141` kare (%20.9) — `karsivirajorta2`, `ortaviraj2`, `011134`, `011706`.
  - **Test:** 4 oturum, `107` kare (%15.9) — `karsisoldan`, `ortaviraj`, `011410`, `virajsol`.
- **En iyi doğrulama (Val):** Epoch `55` — `best_val_loss = 0.036518`
- **Genel Test Seti Metrikleri (`107` kare, `1280×720`):**
  - `x` MAE: `138.13` px | `y` MAE: `28.65` px
  - 2D Öklid — Ortalama: `145.27` px | Medyan: `75.52` px | P90: `383.90` px | RMSE: `206.10` px
- **Oturum Bazlı Test Analizi (Kritik Bulgu):**
  - `karsisoldan` (`27` kare): Ortalama **`33.8` px**, Medyan **`19.1` px**
  - `session_20261129_011410_505457` (`29` kare): Ortalama **`50.1` px**, Medyan **`28.2` px**
  - `ortaviraj` (`20` kare): Ortalama `249.3` px, Medyan `234.0` px
  - `virajsol` (`31` kare): Ortalama `264.3` px, Medyan `253.7` px
  - **Neden?** `experiments/lane_exp3_full_224x128/test_overlays/` incelendiğinde (`test_05`, `test_13`, `test_15`), `ortaviraj` ve `virajsol` oturumlarının ilk karelerindeki keskin sol virajlarda insan etiketi merkezde (`x ≈ 500–644`) bırakılmışken, **model (kırmızı nokta) veri setinin genel kuralını öğrenip doğru şekilde sola (`x ≈ 100–250`) dönmüştür.** Bu durum etiket tutarlılığının regresyon performansına etkisini gösteren önemli bir akademik bulgudur.

### Deney 3 (Revize) — Temizlenmiş Etiketlerle Genişletilmiş Set (`673 ok`, `224×128`, `80 epoch`) (29 Kasım 2026)
- **Yapılan Düzeltme:** `ortaviraj` ve `virajsol` oturumlarındaki tutarsız viraj etiketleri `--review --session` ile düzeltildi (`673 ok`: Train `466` [19 oturum], Val `101` [3 oturum], Test `106` [4 oturum — aynı test oturumları]).
- **En iyi doğrulama (Val):** Epoch `47` — `best_val_loss = 0.023139`
- **Test Seti Metrikleri (`106` kare, `1280×720`):**
  - `x` MAE: **`79.60` px** | `y` MAE: **`19.75` px** (`%2.7` yükseklik)
  - 2D Öklid — Ortalama: **`86.43` px** | Medyan: **`48.44` px** | P90: **`205.31` px** | RMSE: **`127.26` px**
- **Oturum Bazlı İyileşme (`Deney 3 İlk` → `Deney 3 Revize`):**
  - `ortaviraj` Medyan: `234.0 px` → **`70.1 px`** (**%70.0 ↓**)
  - `virajsol` Medyan: `253.7 px` → **`96.0 px`** (**%62.2 ↓**)
  - `karsisoldan` Medyan: **`30.6 px`** (Ortalama `41.2 px`)
  - `session_20261129_011410_505457` Medyan: **`31.4 px`** (Ortalama `49.8 px`)

### Tüm Deneylerin Genel Karşılaştırması

| Metrik | Deney 1 (Pilot `160×90`, 58 test) | Deney 2 (Pilot `224×128`, 58 test) | Deney 3 İlk (`674 ok`, 107 test) | Deney 3 Revize (`673 ok`, 106 test) | Deney 3 İlk → Revize |
|---|---:|---:|---:|---:|---:|
| `x` MAE (px) | 65.75 | **39.28** | 138.13 | **79.60** | **%42.4 ↓** |
| `y` MAE (px) | 38.16 | 24.75 | 28.65 | **19.75** | **%31.1 ↓** |
| 2D Öklid Ort. (px) | 80.00 | **51.24** | 145.27 | **86.43** | **%40.5 ↓** |
| 2D Öklid Medyan (px) | 58.69 | **37.20** | 75.52 | **48.44** | **%35.9 ↓** |
| 2D Öklid P90 (px) | 156.49 | **113.69** | 383.90 | **205.31** | **%46.5 ↓** |
| 2D Öklid RMSE (px) | 99.57 | **69.76** | 206.10 | **127.26** | **%38.3 ↓** |

### Deney 4 — Gerçek RC Araç Viraj Çıkışı + Gece Verisi (`933 ok`, `224×128`, `80 epoch`) (30 Kasım 2026)
- **Eklenen Veriler:** `viraj1` (`141 ok`, `x: 46..1261`) ve `viraj1gece` (`119 ok`, `x: 52..1187`) — gerçek RC araç üzerinden tam sağ/sol viraj giriş, orta ve çıkış geçişleri.
- **Veri Seti & Split (`ml/lane/split.py`, `seed=42`):**
  - **Train:** 17 oturum, `603` kare (%64.6) — `viraj1` ve `viraj1gece` dahil.
  - **Val:** 6 oturum, `189` kare (%20.3).
  - **Test:** 5 oturum, `141` kare (%15.1) — `karsivirajorta2`, `ortaviraj2`, `sagdan`, `011254`, `011639`.
- **En iyi doğrulama (Val):** Epoch `40` — `best_val_loss = 0.026856` (`test_loss = 0.036518`)
- **Test Seti Metrikleri (`141` ağır viraj ağırlıklı test karesi, `1280×720`):**
  - `x` MAE: **`90.09` px** (`%7.0` genişlik) | `y` MAE: **`40.03` px** (`%5.6` yükseklik)
  - 2D Öklid — Ortalama: **`107.14` px** | Medyan: **`84.54` px** | P90: **`206.44` px** | RMSE: **`136.17` px**
- **Checkpoint & Kayıtlar:** `checkpoints/lane_exp4_full_224x128_best.pt`, `experiments/lane_exp4_full_224x128/metrics.json`, `experiments/lane_exp4_full_224x128/loss_curve.png`

### Deney 5 — Şerit Odaklı Gelişmiş Veri Artırma Ablation (`933 ok`, `224×128`, `80 epoch`) (30 Kasım 2026)
- **Değişiklik (`ml/lane/dataset.py`):** Aynı train/val/test bölünmesi (`603 / 189 / 141`) ve aynı `LaneCNN` mimarisi üzerinde sadece train aşamasına geometrik + fotometrik artırmalar eklendi:
  - Yatay ayna (`p=0.5`), affine kaydırma + döndürme (`±12%` yatay kaydırma, `±4%` dikey, `±8°` açı, `p=0.65`, hedef `(x, y)` koordinatı aynı matrisle güncellenir),
  - Genişletilmiş parlaklık/kontrast (`alpha: 0.75..1.25`, `beta: ±35`), sentetik gölge (`p=0.35`), bölgesel silme / cutout (`p=0.30`), Gaussian blur (`p=0.2`).
- **En iyi doğrulama (Val):** Epoch `63` — `best_val_loss = 0.027172` (`test_loss = 0.044840`)
- **Test Seti Metrikleri (`141` ağır viraj ağırlıklı test karesi, Deney 4 ile birebir aynı test seti):**
  - `x` MAE: `90.09` → **`82.56` px** (**%8.4 ↓**) | `y` MAE: `40.03` → **`38.52` px** (**%3.8 ↓**)
  - 2D Öklid — Ortalama: `107.14` → **`98.84` px** (**%7.7 ↓**) | Medyan: `84.54` → **`75.26` px** (**%11.0 ↓**) | P90: `206.44` → **`190.92` px** (**%7.5 ↓**) | RMSE: `136.17` → **`119.98` px** (**%11.9 ↓**)
- **Checkpoint & Kayıtlar:** `checkpoints/lane_exp5_aug_224x128_best.pt`, `experiments/lane_exp5_aug_224x128/metrics.json`, `experiments/lane_exp5_aug_224x128/loss_curve.png` (Jetson varsayılan checkpoint'i güncellendi).

### Deney 6 — Manuel `virajici2` + `virajgercek` Gerçek Sürüş Verisi (`1.197 ok`, `224×128`, `80 epoch`) (30 Kasım 2026)
- **Eklenen Veriler (Tamamı Manuel İnsan Etiketi):** `virajici2` (`355` işlenen → `141 ok` / `214 skip`) ve `virajgercek` (`448` işlenen → `122 ok` / `326 skip`). Toplam veri seti **`2.410` işlenen kare (`1.197 ok` / `1.213 skip`)**.
- **Veri Seti & Split (`ml/lane/split.py`, `seed=42`):**
  - **Train:** `20` oturum, **`813` kare** (%67.9) — `viraj1`, `viraj1gece`, `virajici2` dahil.
  - **Val:** `4` oturum, **`200` kare** (%16.7) — `virajgercek` dahil.
  - **Test:** `6` oturum, **`184` kare** (%15.4).
- **En iyi doğrulama (Val):** Epoch `34` — `best_val_loss = 0.039630` (`test_loss = 0.040288`)
- **Test Seti Metrikleri (`184` kare, `6` oturum, `1280×720`):**
  - `x` MAE: **`91.31` px** (`%7.1` genişlik) | `y` MAE: **`27.81` px** (`%3.9` yükseklik)
  - 2D Öklid — Ortalama: **`102.21` px** | Medyan: **`56.51` px** | P90: **`247.43` px** | RMSE: **`146.45` px**
- **Checkpoint & Kayıtlar:** `checkpoints/lane_exp6_manual_224x128_best.pt`, `experiments/lane_exp6_manual_224x128/metrics.json`, `experiments/lane_exp6_manual_224x128/loss_curve.png` (Jetson varsayılan checkpoint'i güncellendi).

---

## 4. Pilot Sonrası Ekstra Veri İhtiyacı ve Sonraki Deneyler (Sunum İçin Yol Haritası)

- Pilot veri (340 `ok` kare) eğitim hattını ve mimariyi doğrulamak için başlangıç setidir; nihai model için şu ek veriler planlanmalıdır:
  1. Farklı ışık/gölge koşullarında ek çekimler,
  2. Sağ/sol sapma ve her iki viraj yönü için dengeli ek oturumlar,
  3. Nihai RC aracın kendi kamera montajından alınacak doğrulama/eğitim kareleri,
  4. **Ablation & Cross-Validation:** Veri artırma açık/kapalı karşılaştırması ve oturum bazlı `GroupKFold` deneyleri.

---

## 5. Jetson Orin Nano Gerçek Zamanlı Performans ve Pist Sürüş Telemetrisi (30 Kasım 2026)

Jetson Orin Nano üzerinde `runtime/jetson/lane_autonomous.py` ile toplam **13 otonom sürüş/test oturumu** (`17.510` kare, toplam `~763.6 sn` kayıt) gerçekleştirilmiştir. Tüm oturumlarda `LaneCNN` (`lane_exp4_full_224x128_best.pt`) PyTorch CPU üzerinde çalışmasına rağmen gerçek zamanlı hızda stabil kalmıştır:

- **Çıkarım Gecikmesi (`infer_ms`):** Oturum ortalamaları **`11.1 – 13.5 ms`** (medyan `10.8 – 13.5 ms`, tepe `28.1 – 44.7 ms`).
- **Uçtan Uca FPS (`fps`):** Kamera okuma + önişleme + CNN çıkarımı + PD kontrol + seri haberleşme dahil oturum ortalamaları **`21.0 – 28.4 FPS`**.
- **Öne Çıkan Uzun Pist Sürüşleri (`telemetry.csv` analizi):**

| Oturum | Kare | Süre | Ort. `infer_ms` | Ort. `FPS` | Yön Dağılımı (`SOL / DUZ / SAG`) | Yön Değişimi | `mean \|error\|` | PWM Aralığı (`L / R`) | Ort. `\|ΔL\| / \|ΔR\|` |
|---|---:|---:|---:|---:|---|---:|---:|---|---:|
| `jetson_auto_20261130_174427` | 3.406 | 137.6 s | 12.3 ms | 25.2 | `1481 / 628 / 1297` | `1.55 / s` | `0.122` | `[40,85] / [32,85]` | `0.96 / 0.70` |
| `jetson_auto_20261130_175442` | 1.954 | 83.7 s | 12.8 ms | 23.9 | `583 / 481 / 890` | `1.71 / s` | `0.100` | `[0,145] / [0,145]` | — |
| `jetson_auto_20261130_193452` | 3.105 | 134.4 s | 12.9 ms | 23.6 | `1543 / 574 / 988` | `2.11 / s` | `0.143` | `[-30,125] / [-30,125]` | `5.51 / 4.41` |
| `jetson_auto_20261130_193917` | 944 | 40.0 s | 12.9 ms | 24.1 | `363 / 121 / 460` | `1.55 / s` | `0.124` | `[-20,110] / [-20,110]` | — |
| `jetson_auto_20261130_200123` (EMA+PD) | 2.266 | 99.1 s | 12.8 ms | 23.5 | `1430 / 493 / 343` | **`1.57 / s`** | `0.145` | **`[0,112] / [0,112]`** | **`3.71 / 3.38`** |

- **Kontrol Optimizasyonu Bulgusu (`193452` vs `200123`):** EMA (`alpha=0.45`) + PD (`kp=3.5, kd=1.2`) + `base_pwm=62`, `min_inner_pwm=0` güncellemesi sonrası (`200123`), önceki agresif/ters PWM'li sürüşe (`193452`) kıyasla yön değişim salınımı **`2.11/s` → `1.57/s` (%25.6 azalma)**, kareler arası ortalama PWM sıçraması ise sol motorda **`5.51` → `3.71` (%32.7 azalma)**, sağ motorda **`4.41` → `3.38` (%23.4 azalma)** seviyesine düşmüştür. Ayrıca `min_inner_pwm=0` ile karton pisti kaydıran ters yönlü (`-30`) iç tekerlek frenlemesi tamamen ortadan kaldırılmıştır.

---

## 6. Deney 6 Sonrası Gerçek Pist Doğrulaması, Etiket Analizi ve Yeniden Eğitim Kararı (1 Aralık 2026)

- **Gözlemlenen Pist Davranışı:** Deney 6 modeli (`lane_exp6_manual_224x128_best.pt`) çevrimdışı test setinde `euclid_median=56.51 px` değerine ulaşmasına rağmen gerçek karton pistte **virajları dönememekte, virajlarda dışarı taşmakta ve şerit kenarında kararsızlaşmaktadır**.
- **Veri Seti ve Etiket Denetimi (`data/lane/annotations/etiketler.csv`, `31` oturum / `2.410` kare):**
  1. **Aşırı `skip` Oranı (%50.3):** Toplam `2.410` karenin `1.213` tanesi `skip` edilmiştir. Özellikle gerçek RC araçla çekilen kritik viraj oturumlarında eleme oranı çok yüksektir: `virajgercek` (`%72.8 skip`), `virajici2` (`%60.3 skip`), `viraj1` (`%59.8 skip`), `viraj1gece` (`%58.2 skip`). Bu nedenle model, viraj kenarına yaklaşılan veya tek şerit çizgisinin kaldığı "toparlama (recovery)" karelerini eğitimde görememiş ve gerçek sürüşte dağılım dışı (Out-of-Distribution) durumlarda başarısız olmuştur.
  2. **Sol / Sağ Dengesizliği (`x` dağılımı):** `1.197` adet `ok` karenin `678`'i sola (`x < 560 px`, %56.6), `217`'si merkeze (`560–720 px`, %18.1), `302`'si sağa (`x > 720 px`, %25.2) işaretlidir (`x` ortalaması `505.0 px`, `1280 px` merkezin solundadır).
  3. **`y` (Bakış Mesafesi) Tutarsızlığı:** `ok` karelerde `y` koordinatı `181` ile `713 px` arasında yayılmıştır (ortalama `447.9 px`, standart sapma `79.0 px`). Kontrolcü (`lane_autonomous.py`) dönüş kararında yalnızca `x` koordinatını kullandığından, aynı virajda farklı derinliklere (`y`) tıklanması modele çelişkili dönüş hedefleri vermiştir.
  4. **Araç / Kamera Geometrisi Karışması:** İlk oturumlar (demo araç) ile gerçek RC araç oturumları (`viraj1`, `viraj1gece`, `virajgercek`, `virajici2`) aynı eğitim havuzunda birleştirilmiştir; ayrıca `karsivirajorta` oturumu `24/24` (%100) `skip` durumundadır.
  5. **Çevrimdışı Metrik vs. Kapalı Döngü (Closed-Loop) Farkı:** Tek karelik piksel MAE/Öklid hatasının düşük olması, gerçek zamanda birbirini besleyen direksiyon hatalarına (covariate shift) karşı dayanıklılığı garanti etmemektedir.
- **Alınan Karar (Yeni Eğitim Yol Haritası):**
  1. Mevcut ham oturumlardan `data/lane/pilot_v2/raw` altında **`477` karelik (`9` oturum)** dengeli bir pilot set oluşturuldu. İlk 30–50 etiket diğer sohbette incelenip onaylanmadan tüm veri etiketlemesi veya eğitim başlatılmayacaktır.
  2. Etiketleme ve ML hattı (`tools/labeling/lane_labeler.py`, `ml/lane/split.py`, `dataset.py`, `model.py`, `train.py`) 3 durumu (`ok`, `no_target`, `skip`) destekleyecek şekilde güncellendi: `ok` karelerde koordinat + geçerlilik, `no_target` karelerde yalnızca geçerlilik (`BCEWithLogitsLoss`, koordinat loss'u maskeli), `skip` ise tamamen eğitim dışı bırakılır; eski `skip` kareleri otomatik `no_target`'a dönüştürülmez.
  3. ESP32-S3 firmware'i (`test.jetson.ino`) ve seri protokolü (`M,<sol>,<sag>`, `X`) değiştirilmeden korundu.
  4. `runtime/jetson/lane_autonomous.py` içine başlangıçta durmuş açılan, kamera+model hazır olmadan `START`'ı etkinleştirmeyen, `MUDAHALE (M)` işaretli masaüstü paneli ile ayrı iş parçacığında sınırlı kuyruklu video kaydı (`overlay.mp4`, `telemetry.csv`, SHA-256 hash'li `session.json`) eklendi.
  5. **Ön Doğrulama (Windows sentetik testler):** Tüm Python dosyalarında `py_compile` geçti; `verify_pipeline.py` ile 2 çıkışlı `lane_exp6_manual_224x128_best.pt` yüklemesi (`has_validity_head=False`), 3 çıkışlı maskeli loss döngüsü ve `BoundedVideoRecorder` (`mp4v`, `15` kare, `0.6 s`) geri okuma testi doğrulandı. Jetson üzerinde gerçek encoder/FPS karşılaştırması ve kameradan motora toplam gecikme henüz ölçülmemiştir (`not_measured`).

### Deney 7 — Pilot v2 (3 Çıkışlı `ok / no_target / skip`, `378` Kullanılabilir Kare, `224×128`, `80 epoch`) (1 Aralık 2026)
- **Veri Seti & Oturum Bazlı Bölme (`data/lane/pilot_v2/splits/`, `seed=42`):**
  - `477` pilot kareden `99` `skip` eğitim dışında bırakıldı; toplam **`378` kullanılabilir kare** (`315 ok`, `63 no_target`):
  - **Train (`6` oturum, `262` kare — `%69.31`):** `209 ok`, `53 no_target` (`dusuk_isik_ortadan`, `karsiortadan`, `karsisagdan`, `ortaviraj2`, `viraj1gece`, `virajici2`).
  - **Val (`1` oturum, `56` kare — `%14.81`):** `49 ok`, `7 no_target` (`viraj1`).
  - **Test (`2` oturum, `60` kare — `%15.87`):** `57 ok`, `3 no_target` (`karsisoldan`, `karsivirajsol`).
- **Mimari & Loss (`predict_validity=True`):** `LaneCNN` (`175,535` parametre); `ok` karelerde `SmoothL1Loss(beta=0.05)` + `BCEWithLogitsLoss`, `no_target` karelerde yalnızca `0.25 × BCEWithLogitsLoss` (koordinat loss'u maskeli).
- **En iyi doğrulama (Val):** Epoch `50` — `best_val_loss = 0.047455` (`test_loss = 0.072419`).
- **Bağımsız Test Seti Metrikleri (`60` kare, `1280×720`):**
  - **Koordinat (`57 ok` kare):** `x` MAE: **`115.80` px** | `y` MAE: **`21.64` px** | 2D Öklid Ort.: **`123.00` px** | Medyan: **`95.14` px** | P90: **`260.56` px** | RMSE: **`164.66` px**.
  - **Oturum Bazlı:** `karsisoldan` (`27 ok`, `3 no_target`): ort. **`86.40` px**, medyan **`45.92` px** | `karsivirajsol` (`30 ok`): ort. **`155.94` px**, medyan **`121.67` px**.
  - **Hedef Geçerliliği (`60` kare, eşik `0.50`):** `validity_acc = 0.9500`, `validity_tpr = 0.9649`, `validity_tnr = 0.6667` (`3` adet `no_target` kareden `2`'si doğru reddedildi).
- **`karsisoldan` 27–32 Kareleri (Bağımsız Test İncelemesi):** `frame_000027..32` karelerinin tamamı `ok` etiketlidir; `GT: (885,429) → (885,429) → (885,429) → (353,431) → (368,434) → (256,435)` iken model tahminleri `(1047.0,442.9) → (798.2,422.2) → (628.6,415.8) → (595.4,431.6) → (517.4,432.5) → (373.7,430.7)` ve geçerlilik skorları `0.9838–0.9991` olarak ölçülmüştür.
- **Checkpoint & Kayıtlar:** `checkpoints/lane_pilot_v2_3out_224x128_best.pt`, `experiments/lane_pilot_v2_3out_224x128/metrics.json`, `loss_curve.png`, `test_overlays/`.

### Deney 8 — Yeniden Etiketlenen v2 Seti (Kısmi Tamamlanan `1.997` Kare, `GTX 1650 CUDA`, `224×128`, `80 epoch`) (1 Aralık 2026)
- **Veri Seti & Oturum Bazlı Bölme (`data/lane/annotations/etiketler_v2.csv` → `data/lane/splits_v2/`, `seed=42`):**
  - İşaretlenen `1.997` kareden `769` `skip` eğitim dışında bırakıldı; toplam **`1.228` kullanılabilir kare** (`1.065 ok`, `163 no_target`, `y` aralığı `418..698 px`, `std=42.9 px`):
  - **Train (`14` oturum, `812` kare — `%66.12`):** `678 ok`, `134 no_target` (`viraj1`, `viraj1gece`, `virajgercek` dahil).
  - **Val (`8` oturum, `202` kare — `%16.45`):** `193 ok`, `9 no_target`.
  - **Test (`7` oturum, `214` kare — `%17.43`):** `194 ok`, `20 no_target` (`virajici2`, `karsivirajsol`, `ortaviraj2` dahil).
- **Eğitim Ortamı & Ayarlar:** `cuda (NVIDIA GeForce GTX 1650)`, `batch_size=32`, `epochs=80`, `predict_validity=True` (`175,535` parametre).
- **En iyi doğrulama (Val):** Epoch `34` — `best_val_loss = 0.039774` (`test_loss = 0.083963`).
- **Bağımsız Test Seti Metrikleri (`214` kare, `1280×720`):**
  - **Koordinat (`194 ok` kare):** `x` MAE: **`111.14` px** | `y` MAE: **`31.30` px** | 2D Öklid Ort.: **`121.00` px** | Medyan: **`78.24` px** | P90: **`266.93` px** | RMSE: **`164.49` px**.
  - **Oturum Bazlı:** `011441` medyan **`67.76` px**, `sagdan` medyan **`68.03` px**, `012040` medyan **`76.05` px**, `ortaviraj2` medyan **`77.26` px**, `karsivirajsol` medyan **`79.18` px**, `karsivirajorta` medyan **`111.53` px**, `virajici2` (`50 ok`, `20 no_target`) medyan **`151.24` px**.
  - **Hedef Geçerliliği (`214` kare, eşik `0.50`):** `validity_acc = 0.9673`, `validity_tpr = 1.0000` (`194/194`), `validity_tnr = 0.6500` (`13/20`).
- **Checkpoint & Kayıtlar:** `checkpoints/lane_v2_3out_224x128_best.pt`, `experiments/lane_v2_3out_224x128/metrics.json`, `loss_curve.png`, `test_overlays/`.

---

## 7. Donanım / Test Ortamı Revizyonu — `track_v2` Pist Geometrisi ve Altyapı Hazırlığı (1 Aralık 2026)

- **Kullanıcı Gözlemi (Doğrulanmış Kontrollü Oran Değildir):**
  - Önceki modellerde bazı virajlar alınabilirken diğerlerinde dışarı taşma veya hedef kaybı yaşanmıştır.
  - Pilotun hedef geçerliliği çıkışı bazı hedef kayıplarında durmayı sağlamış; kenardan yolu ortalama ve kalkış davranışı önceki modele göre daha tutarlı bulunmuştur (müdahaleler her zaman işaretlenmemiştir).
- **Log Bulgusu (`jetson_auto_20261201_054747`, ~39.86–40.11 s):**
  - Önceki sürüş logunda geçerlilik skoru eşik altına düştüğünde, ardışık geçersiz kare sayacı dolana kadar anlamsız koordinatların PWM üretiminde kullanılabildiği görülmüştür.
- **Ortam Revizyonu (`track_v2`):**
  - Fiziksel pistteki köşeli dönüşler daha geniş ve yuvarlatılmış virajlarla değiştirilmiş ve yeni pist `track_v2` olarak adlandırılmıştır.
  - Pist değişikliği ile model değişikliğinin etkilerini ayırmak için eski veri/etiket/split/checkpoint'ler korunmuş; `data/lane/track_v2/` altında ayrı klasör yapısı, oturum metadata'sı (`track_version`, `lighting`, `direction`, `camera_mount`, `source`) ve `--aug-profile` seçeneği (`none` / `basic` / `heavy`) hazırlanmıştır.
- **Doğrulanan Sentetik Yazılım Testleri vs. Fiziksel Durum:**
  - *Sentetik doğrulama (Windows):* `LaneControlTracker` ile geçersiz karede anında `X` gönderimi, EMA/türev geçmişinin kirletilmemesi, `HEDEF_KAYBI` kilidi ve `START` sonrası temiz başlangıç; ayrıca `LaneTargetDataset` augmentation profilleri ve CLI arayüzleri sentetik testlerle doğrulanmıştır.
  - *Fiziksel doğrulama (açık):* `track_v2` üzerinde henüz fiziksel araç sürüşü yapılmamıştır.

### Deney 9 — `track_v2` İlk Modeli (`lane_track_v2_exp1_224x128`, `GTX 1650 CUDA`, `224×128`, `80 epoch`) (1 Aralık 2026)
- **Veri Seti & Etiket Denetimi (`data/lane/track_v2/annotations/etiketler.csv`):**
  - Toplam **`979`** kare (`1280×720`, eksik/bozuk `0`, koordinat sınırı dışı `0`, birebir kopya `0`):
    - `v2_aydinlik_elle_01`: `352 ok`, `22 no_target`, `335 skip` (`709` kare)
    - `v2_aydinlik_elle_01_test`: `207 ok`, `0 no_target`, `63 skip` (`270` kare)
  - `ok` koordinat dağılımı: `x: 15..1142 px` (ort. `477.3`, std `303.9`; `<560: 350`, `560–720: 55`, `>720: 154`), `y: 420..474 px` (ort. **`431.9` px**, std **`5.0` px** — `%60` kuralıyla yüksek tutarlılık).
- **Bölme (`data/lane/track_v2/splits/`):**
  - **Train (`306` kare — `v2_aydinlik_elle_01` ilk kısım):** `284 ok`, `22 no_target`.
  - **Val (`68` kare — `v2_aydinlik_elle_01` son bitişik blok):** `68 ok`, `0 no_target`. *(Sınırlılık: Yalnızca 1 eğitim oturumu bulunduğu için `val` ayrı oturumdan değil, aynı oturumun sonundaki bitişik bloktan ayrılmıştır ve `no_target` içermemektedir.)*
  - **Test (`207` kare — ayrı oturum `v2_aydinlik_elle_01_test`):** `207 ok`, `0 no_target`.
- **Eğitim Ayarları:** `LaneCNN` (`175,535` parametre, `predict_validity=True`), `cuda (NVIDIA GeForce GTX 1650)`, `batch_size=32`, `epochs=80`, `seed=42`, `aug_profile=basic` (yatay ayna + hafif parlaklık/kontrast + hafif blur; ağır affine/cutout kapalı).
- **En iyi doğrulama (Val):** Epoch `68` — `best_val_loss = 0.041427` (`test_loss = 0.034477`).
- **Bağımsız Test Oturumu Metrikleri (`v2_aydinlik_elle_01_test`, `207 ok` kare, `1280×720`):**
  - `x` MAE: **`111.03` px** | `y` MAE: **`10.63` px**
  - 2D Öklid — Ortalama: **`112.49` px** | Medyan: **`86.72` px** | P90: **`252.22` px** | RMSE: **`142.19` px**
  - **Geçerlilik Confusion Matrix (eşik `0.50`):** `TP=207, FN=0, FP=0, TN=0` (`validity_acc=1.0000`, `validity_tpr=1.0000`, skor aralığı `0.9929..0.9999`). Test setinde `no_target` karesi bulunmadığı için `TNR` ölçülmemiştir.
- **Hata Analizi (En Yüksek Hatalı Kareler):** En yüksek 8 hata (`331.2–383.0 px`) `frame_000162..frame_000176` aralığındaki ardışık keskin sol viraj karelerinde görülmüştür; bu karelerde sağ şerit çizgisi görünürken sol çizgi kadraj dışındadır ve model sola (`x=129..388`) yönelirken insan etiketi `x=512..725` bandındadır.
- **Checkpoint & Kayıtlar:** `checkpoints/lane_track_v2_exp1_224x128_best.pt`, `experiments/lane_track_v2_exp1_224x128/metrics.json`, `history.json`, `loss_curve.png`, `test_predictions.json`, `test_overlays/`.

### Deney 10 — `track_v2` İki Aşamalı Eğitim ve Karşılaştırma (2 Aralık 2026)
- **Etiket & Oturum Envanteri (`data/lane/track_v2/annotations/etiketler.csv`, güncel doğrudan okuma):**
  - `v2_aydinlik_elle_01` (`709` kare): `352 ok`, `22 no_target`, `335 skip`
  - `v2_aydinlik_elle_01_test_20261202_002845` (`621` kare, `0` etiketsiz): `331 ok`, `3 no_target`, `287 skip`
  - `v2_aydinlik_elle_01_test` (`270` kare — ayrı test oturumu): `207 ok`, `0 no_target`, `63 skip`
- **Aşama 1 (`lane_track_v2_stage1_224x128_best.pt`, sıfırdan, `lr=0.001`, `80 epoch`, `aug_profile=basic`):**
  - **Split (`splits_stage1/`):** Train `306` (`284 ok / 22 no_target` — `v2_aydinlik_elle_01` ilk %82), Val `68` (`68 ok / 0 no_target` — aynı oturumun son %18 bitişik bloğu), Test `207` (`v2_aydinlik_elle_01_test`).
  - **En iyi Val:** Epoch `55` (`best_val_loss = 0.043108`).
- **Aşama 2 (`lane_track_v2_stage2_224x128_best.pt`, `--init-ckpt` Aşama 1'den devam, `lr=0.0002`, `60 epoch`, `aug_profile=basic`):**
  - **Split (`splits_stage2/`):** Train `426` (`v2_aydinlik_elle_01_test_20261202_002845` ilk %82 [`272 ok / 1 no_target`] + Aşama 1 train'den %50 replay [`142 ok / 11 no_target`]), Val `129` (`68 ok` Aşama 1 val + `59 ok / 2 no_target` yeni oturum son %18), Test `207` (aynı `v2_aydinlik_elle_01_test`).
  - **En iyi Val:** Epoch `54` (`best_val_loss = 0.030302`).
- **Aynı Görülmemiş Test Oturumunda Karşılaştırma (`v2_aydinlik_elle_01_test`, `207 ok` kare, `1280×720`):**

| Metrik | Aşama 1 (`lr=0.001`) | Aşama 2 (`lr=0.0002` + replay) | Değişim |
|---|---:|---:|---:|
| `x` MAE (px) | 121.88 | **86.77** | **%28.8 ↓** |
| `y` MAE (px) | 9.65 | **6.61** | **%31.5 ↓** |
| 2D Öklid Ort. (px) | 123.23 | **87.76** | **%28.8 ↓** |
| 2D Öklid Medyan (px) | 94.58 | **70.13** | **%25.9 ↓** |
| 2D Öklid P90 (px) | 263.30 | **203.76** | **%22.6 ↓** |
| 2D Öklid RMSE (px) | 154.72 | **111.63** | **%27.9 ↓** |

- **Geçerlilik & Sınırlılıklar:** Her iki model de `207/207` `ok` kareyi geçerli (`TPR=1.0`, skor `0.9962–1.0` / `0.9992–1.0`) bulmuştur; ancak test oturumunda `no_target` karesi bulunmadığından (`0` adet) hedef kaybı (`K`) reddetme başarısı (`TNR`) güvenilir biçimde ölçülmemiştir. Ayrıca `val` bölümleri ayrı oturumlardan değil, eğitim oturumlarının bitişik son bloklarından ayrıldığı için tam bağımsız değildir.

### Deney 11 — Sıfırdan Yeniden Etiketlenen `track_v2` Seti (`lane_track_v2_relabel_224x128`, `GTX 1650 CUDA`, `80 epoch`) (2 Aralık 2026)
- **Veri Seti & Split (`data/lane/track_v2/splits_v2_relabel/`):**
  - `1.600` kare sıfırdan yeniden etiketlendi (`v2_aydinlik_elle_01`: `336 ok / 16 no_target / 357 skip`; `20261202_002845`: `299 ok / 17 no_target / 305 skip`; `v2_aydinlik_elle_01_test`: `191 ok / 0 no_target / 79 skip`).
  - **Train (`547` kare — iki eğitim oturumunun ilk %82 bitişik blokları):** `527 ok`, `20 no_target`.
  - **Val (`121` kare — iki eğitim oturumunun son %18 bitişik blokları):** `108 ok`, `13 no_target`.
  - **Test (`191` kare — ayrı `v2_aydinlik_elle_01_test` oturumu):** `191 ok`, `0 no_target`.
- **Ayarlar:** `LaneCNN` (`175,535` parametre, `predict_validity=True`), `224×128`, `crop_top_frac=0.15`, `batch_size=32`, `lr=0.001`, `seed=42`, `aug_profile=basic`, `cuda (NVIDIA GeForce GTX 1650)`.
- **En iyi doğrulama (Val):** Epoch `36` (`best_val_loss = 0.068001` yaklaşık — bkz. `metrics.json`).
- **Bağımsız Test Oturumu Metrikleri (`191 ok` kare, `1280×720`):**
  - `x` MAE: **`67.19` px** | `y` MAE: **`7.67` px**
  - 2D Öklid — Ortalama: **`68.87` px** | Medyan: **`55.35` px** | P90: **`135.68` px** | RMSE: **`89.54` px**
  - **Geçerlilik:** `191/191` `ok` kare geçerli (`validity_acc=1.0`, `validity_tpr=1.0`); test setinde `no_target` karesi bulunmadığından `TNR` ölçülmemiştir.
- **Checkpoint & Kayıtlar:** `checkpoints/lane_track_v2_relabel_224x128_best.pt`, `experiments/lane_track_v2_relabel_224x128/`.

### Deney 12 — Gözden Geçirilmiş `track_v2` Seti (`lane_track_v2_review_224x128`, `GTX 1650 CUDA`, `80 epoch`) (3 Aralık 2026)
- **Veri Seti & Split (`data/lane/track_v2/splits_v2_review/`):**
  - Gözden geçirme sonrası karanlık kareler (`frame_000403..000412`) ve belirsiz kareler `skip` yapıldı; tüm oturumlarda `no_target` sayısı `0` oldu (`v2_aydinlik_elle_01`: `391 ok / 318 skip`; `20261202_002845`: `259 ok / 362 skip`; `v2_aydinlik_elle_01_test`: `188 ok / 82 skip`).
  - **Train (`532 ok`):** `v2_aydinlik_elle_01` (`320 ok`) + `20261202_002845` (`212 ok`).
  - **Val (`118 ok`):** `v2_aydinlik_elle_01` (`71 ok`) + `20261202_002845` (`47 ok`).
  - **Test (`188 ok` — ayrı `v2_aydinlik_elle_01_test` oturumu):** `188 ok`, `0 no_target`.
- **Ayarlar:** `LaneCNN` (`175,535` parametre, `predict_validity=True`), `224×128`, `crop_top_frac=0.15`, `batch_size=32`, `lr=0.001`, `seed=42`, `aug_profile=basic`, `cuda (NVIDIA GeForce GTX 1650)`. En iyi epoch: `28`.
- **Aynı Test Seti (`splits_v2_review/test.csv`, `188 ok` kare) Üzerinde Deney 11 vs. Deney 12 Karşılaştırması:**

| Metrik (`188 ok` kare) | Deney 11 (`relabel`) | Deney 12 (`review`) | Fark |
|---|---:|---:|---:|
| Test Loss | **0.01695** | 0.02722 | +%60.6 ↑ |
| `x` MAE (px) | **63.98** | 89.77 | +%40.3 ↑ |
| `y` MAE (px) | **7.70** | 11.72 | +%52.2 ↑ |
| 2D Öklid Ort. (px) | **65.85** | 92.33 | +%40.2 ↑ |
| 2D Öklid Medyan (px) | **47.01** | 72.77 | +%54.8 ↑ |
| 2D Öklid P90 (px) | **144.49** | 193.09 | +%33.6 ↑ |
| 2D Öklid RMSE (px) | **87.73** | 117.56 | +%34.0 ↑ |

- **Önemli Not:** Tüm `no_target` etiketleri `ok`/`skip` olarak değiştirildiği için (`0 no_target`), Deney 12 modeli hedef kaybı (`K`) reddetmeyi öğrenemez (`TNR` ölçülemez).
- **Checkpoint & Kayıtlar:** `checkpoints/lane_track_v2_review_224x128_best.pt`, `experiments/lane_track_v2_review_224x128/`.






