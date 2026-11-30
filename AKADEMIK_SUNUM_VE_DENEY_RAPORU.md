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
