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

---

## 4. Pilot Sonrası Ekstra Veri İhtiyacı ve Sonraki Deneyler (Sunum İçin Yol Haritası)

- Pilot veri (340 `ok` kare) eğitim hattını ve mimariyi doğrulamak için başlangıç setidir; nihai model için şu ek veriler planlanmalıdır:
  1. Farklı ışık/gölge koşullarında ek çekimler,
  2. Sağ/sol sapma ve her iki viraj yönü için dengeli ek oturumlar,
  3. Nihai RC aracın kendi kamera montajından alınacak doğrulama/eğitim kareleri,
  4. **Ablation & Cross-Validation:** Veri artırma açık/kapalı karşılaştırması ve oturum bazlı `GroupKFold` deneyleri.
