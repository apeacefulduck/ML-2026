# Otonom RC Araç — Sıfırdan CNN Tabanlı Şerit Takibi ve Trafik İşareti Algılama

**Kocaeli Üniversitesi — Makine Öğrenmesi Dersi Projesi (2026–2027 Güz)**  
**Ekip:** Taha Akbulut, Mert Uzun

Bu proje, tamamen ekip tarafından toplanan veri setleriyle **sıfırdan eğitilmiş (pretrained ağırlık / transfer learning kullanılmadan)** iki ayrı CNN modeli kullanan, Jetson Orin Nano Super + ESP32-S3 tabanlı otonom RC araç prototipidir.

---

## Temel Mimari İlkeler

- **Şerit Takibi CNN (`LaneCNN`):** Kamera görüntüsünden aracın izlemesi gereken hedef noktanın `(x, y)` koordinatlarını regresyonla tahmin eder.
- **Trafik İşareti CNN (`SignCNN`):** `STOP (DUR)` ve `Yaya geçidi` işaretlerini sınıf + bounding box olarak algılar (negatif/arka plan kareler dahil).
- **Yerel Engel Güvenliği (ESP32-S3):** `VL53L0X` ToF mesafe sensöründen gelen ölçümlere göre kural tabanlı acil duruş uygular; Jetson veya manuel komutlar bu güvenlik kararını geçersiz kılamaz.

---

## Sistem Blok Şeması

![System Block Diagram](docs/system_block_diagram.svg)

---

## Donanım Mimarisi

| Bileşen | Rol | Not |
|---|---|---|
| **NVIDIA Jetson Orin Nano Super** | Kamera işleme, CNN çıkarımı, sürüş karar katmanı | Ubuntu / Python / PyTorch |
| **ESP32-S3** | L298N motor kontrolü, VL53L0X okuma, yerel güvenlik, Wi-Fi manuel test | USB seri + yerel Wi-Fi |
| **A4Tech PK-925H** | USB kamera | `1280×720` @ 30 FPS |
| **VL53L0X** | I²C ToF mesafe sensörü | Kural tabanlı engel duruşu |
| **L298N + DC Motorlar** | Sağ/sol diferansiyel motor sürüşü | PWM + yön kontrolü |
| **Güç Dağıtımı** | Referans şemada 4S LiPo + DC-DC (19 V / 5 V / 6 V) | Nihai donanım doğrulaması sürüyor |

---

## Şerit Takibi Sonuçları (`LaneCNN` — Pilot + Genişletilmiş Set)

- **Veri Seti:** 27 çekim oturumundan `969` ham kare → `673` kullanılabilir (`ok`), `296` elenen (`skip`) (düşük ışık, karşı yön ve viraj oturumları dahil).
- **Oturum Bazlı Bölme (`Grouped Split`):** Veri sızıntısını önlemek için kareler yerine oturumlar ayrıldı:
  - **Train:** 19 oturum (`466` kare — %69.2)
  - **Validation:** 3 oturum (`101` kare — %15.0)
  - **Test:** 4 oturum (`106` kare — %15.8)
- **Model:** Sıfırdan `LaneCNN` (`175,406` parametre), üstten `%15` kırpma, `SmoothL1Loss(beta=0.05)`.

| Metrik (`1280×720`) | Deney 1 (Pilot `160×90`) | Deney 2 (Pilot `224×128`) | Deney 3 İlk (`674 ok`) | Deney 3 Revize (`673 ok`) |
|---|---:|---:|---:|---:|
| `x` MAE | 65.75 px | **39.28 px** | 138.13 px | **79.60 px** |
| `y` MAE | 38.16 px | 24.75 px | 28.65 px | **19.75 px** |
| 2D Öklid (Ortalama) | 80.00 px | **51.24 px** | 145.27 px | **86.43 px** |
| 2D Öklid (Medyan) | 58.69 px | **37.20 px** | 75.52 px | **48.44 px** |
| 2D Öklid (P90 / RMSE) | 156.49 / 99.57 px | **113.69 / 69.76 px** | 383.90 / 206.10 px | **205.31 / 127.26 px** |

### Eğitim Eğrisi ve Örnek Test Tahmini (`Deney 3 Revize — 224×128`)

| Train vs Validation Loss | Örnek Test Tahmini (Yeşil: Gerçek, Kırmızı: Tahmin) |
|---|---|
| ![Loss Curve](experiments/lane_exp3_revised_224x128/loss_curve.png) | ![Test Overlay](experiments/lane_exp3_revised_224x128/test_overlays/test_00_frame_000001.jpg) |

---

## Klasör Yapısı

```text
├── docs/
│   └── system_block_diagram.svg          # Sistem ve güç blok şeması
├── tools/labeling/
│   └── lane_labeler.py                   # OpenCV tabanlı (x, y) hedef nokta etiketleyici
├── ml/lane/
│   ├── split.py                          # Oturum bazlı train/val/test bölme
│   ├── dataset.py                        # PyTorch Dataset ve eğitim veri artırma
│   ├── model.py                          # Sıfırdan LaneCNN mimarisi
│   └── train.py                          # Eğitim, değerlendirme ve görselleştirme
├── data/lane/
│   ├── annotations/etiketler.csv         # 458 karelik etiket manifesti
│   └── splits/                           # train.csv, val.csv, test.csv
├── experiments/lane_baseline/            # Metrikler, loss grafiği ve test overlay görselleri
├── AGENT_OTONOM_RC_ARAC_PROJE_BAGLAMI.md # Ana proje bağlamı ve teknik kurallar
├── AKADEMIK_SUNUM_VE_DENEY_RAPORU.md     # Sunum ve deney sonuçları raporu
└── CALISMA_GUNLUGU_VE_DURUM.md           # Oturum bazlı çalışma günlüğü
```

---

## Hızlı Başlangıç

```powershell
# 1. Sanal ortam ve bağımlılıklar
python -m venv .venv
.\.venv\Scripts\pip.exe install -r requirements.txt

# 2. Hedef nokta etiketleme (isteğe bağlı)
.\.venv\Scripts\python.exe tools\labeling\lane_labeler.py

# 3. Oturum bazlı veri bölme
.\.venv\Scripts\python.exe ml\lane\split.py

# 4. Sıfırdan LaneCNN eğitimi ve testi
.\.venv\Scripts\python.exe -m ml.lane.train
```
