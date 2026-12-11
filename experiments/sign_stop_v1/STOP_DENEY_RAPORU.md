# STOP Tabelası Algılama (`SignCNN`) — Deney Raporu ve Jetson Çift-Model CUDA Entegrasyonu

**Tarih:** 9 Aralık 2026  
**Kapsam:** Sıfırdan PyTorch `SignCNN` eğitimi (Windows GTX 1650 CUDA), bağımsız test değerlendirmesi ve Jetson Orin Nano Super üzerinde mevcut şerit takibi (`LaneCNN`) ile eş zamanlı `cuda:0` FP32 görsel gözlem entegrasyonu.  
**Güvenlik İlkesi:** STOP algılama çıktısı **yalnızca görsel gözlem amaçlıdır**; hiçbir koşulda durma, hız, PWM, direksiyon veya sürüş durumuna etki etmez.

---

## 1. Veri Seti Doğrulaması (`STOP_v1`)

**Kaynak:** `C:\Users\Tahaa\OneDrive\Belgeler\ChatGPT\ml agent\STOP_v1` (bölümlere dokunulmadı, eski ZIP'ler eklenmedi).  
**Doğrulama Aracı:** `ml/signs/validate_data.py` → `experiments/sign_stop_v1/data_validation.json`

| Bölüm | Toplam Kare | Pozitif (`stop`) | Negatif (kutusuz) | Toplam Kutu | Oturum Sayısı | SHA256 | Boyut (`1280×720`) | Kutu Sınırı |
|---|---:|---:|---:|---:|---:|---|---|---|
| `train` | 394 | 268 | 126 | 268 | 2 | 394/394 OK | 394/394 OK | 268/268 OK |
| `val` | 60 | 30 | 30 | 30 | 1 | 60/60 OK | 60/60 OK | 30/30 OK |
| `test` | 95 | 50 | 45 | 50 | 1 | 95/95 OK | 95/95 OK | 50/50 OK |
| **Toplam** | **549** | **348** | **201** | **348** | **4** | **549/549 OK** | **549/549 OK** | **348/348 OK** |

- **Oturum Ayrımı:** `train ∩ val = ∅`, `train ∩ test = ∅`, `val ∩ test = ∅` (0 çakışma).
- **Sınıf Yapısı:** Tek sınıf `stop` (`COCO category_id = 1`). Negatif kareler `images` listesinde kutusuz olarak korundu.
- **Ön İşleme Farkı:** Şerit modelinin üstten %15 kırpması STOP modeline **uygulanmadı** (`crop_top_frac = 0.0`); çünkü STOP levhalarının önemli bir bölümü görüntünün üst kenarına (`y = 0`) temas etmektedir. Tam `1280×720` kare, oran korunarak `384×216` (`scale = 0.3`, `pad = 0`) boyutuna indirildi; letterbox + ters dönüşüm `16:9` ve `4:3` için birim testiyle doğrulandı.
- **Veri Artırma (Yalnızca `train`):** Hafif parlaklık/kontrast (`alpha ∈ [0.82, 1.18]`, `beta ∈ [-20, 20]`), hafif HSV doygunluk/parlaklık sapması ve hafif hareket bulanıklığı (`3×3` / `5×5`). Yatay aynalama **kesinlikle uygulanmadı** (STOP yazısı ters çevrilmedi).

---

## 2. Model Mimarisi (`SignCNN`) ve Kayıp Fonksiyonu

**Dosyalar:** `ml/signs/model.py`, `ml/signs/loss.py`, `ml/signs/decode.py`

- **Sıfırdan PyTorch Mimari (Pretrained ağırlık / YOLO / transfer öğrenme yok):**
  - Giriş: `3 × 216 × 384` (RGB, `[0, 1]`, FP32).
  - 3 kademeli `stride=2` konvolüsyon omurgası (`3→24→48→96`) + `stride=8` seviyesinde bağlam bloğu (`96→120`, `dilation=2` içeren 3×3 konvolüsyon ile tüm levhayı kapsayan alıcı alan).
  - Çıkış ızgarası: `48 × 27` hücre (`stride = 8`, her hücre `8×8` giriş pikseli).
  - Başlıklar (`1×1 Conv`): `obj_head (1)`, `box_head (4)`, `cls_head (num_classes)`. İleride `crosswalk` eklendiğinde yalnızca `num_classes=2` verilmesi yeterlidir.
  - Parametre sayısı: **`526.350`** (`num_classes=1`).
- **Pozitif Hücre Ataması:** Her gerçek kutunun merkez hücresi ve `3×3` komşuluğunda merkezi kutu içinde kalan hücreler pozitif (`obj=1`) atanır. Her pozitif hücre, merkezinden kutunun sol/üst/sağ/alt kenarlarına olan mesafeleri `(l, t, r, b)` (`softplus` ile `>=0`, stride biriminde) tahmin eder.
- **Çakışma Kuralı:** İki kutu aynı hücreye denk gelirse, **daha küçük alanlı kutu** o hücrenin sahibi olur (standart FCOS kuralı).
- **Negatif Ağırlığı:** `48×27 = 1296` hücrenin büyük çoğunluğu arka plan olduğundan `obj_head` için **Binary Focal Loss** (`alpha=0.25, gamma=2.0`) ve başlangıç biası `-log((1-0.01)/0.01) ≈ -4.595` kullanıldı. Boş kutulu (tamamen negatif) batch'lerde `loss_box = loss_cls = 0`, `loss_obj` sonlu kalır (NaN üretmez).
- **Kutu Kaybı:** Pozitif hücrelerde çözümlenen `[x1, y1, x2, y2]` kutuları üzerinde `1 - GIoU` + `0.25 * SmoothL1(l, t, r, b)`. Toplam kayıp: `loss_obj + 2.0 * loss_box + 0.5 * loss_cls`.
- **Çözümleme ve NMS:** `score = sigmoid(obj) * sigmoid(cls)`, sınıf bazlı saf PyTorch açgözlü NMS (`iou_thresh = 0.45`).

---

## 3. Eğitim Özeti (Yalnızca Windows PC — GTX 1650 CUDA)

- **Donanım & Ortam:** `NVIDIA GeForce GTX 1650` (4 GB VRAM), `PyTorch 2.14.1+cu126`, `param_device=cuda:0`, `tensor_device=cuda:0`.
- **Birim & Overfit Ön Testleri (`ml/signs/test_unit.py`):**
  - Ters letterbox (`16:9` ve `4:3`), boş kutulu batch, kenarda kesilmiş levha, çakışma ataması, `num_classes=2` ve 8 karelik küçük overfit (`loss 3.214 → 0.1453`, `6/6` pozitif, `0/2` yanlış alarm) geçti.
- **Temiz Başlangıç Eğitimi (`ml/signs/train.py`):**
  - Optimizer: `AdamW (lr=0.001, weight_decay=1e-4)` + `CosineAnnealingLR`, `batch_size=8`, `max_epochs=80`, `patience=12`, `seed=42`. (Bellek yetmezliği oluşmadı; hiperparametre değişikliği gerekmedi.)
  - **En iyi epoch:** **`56`** (68. epoch'ta erken durdurma).
  - **Validation sonuçları (en iyi epoch):** `val_AP50 = 1.0000`, `val_AP50:95 = 0.8773`.
  - **Validation PR eğrisinden seçilen güven eşiği:** **`0.8371`** (`val P=1.0000, R=1.0000, F1=1.0000`, `30/30` pozitif, `0/30` yanlış alarm).
- **Kaydedilen Checkpoint:** `checkpoints/sign_stop_v1_384x216_best.pt`
  - SHA256: `d32505dc016c7d2bc66b18cfd9619721ed20d79905c92e1bd658374b4046e85c`
  - İçinde ağırlıklar, mimari, `class_names=["stop"]`, `input_size=[384, 216]`, `preprocess`, `conf_thresh=0.8371`, `nms_iou=0.45` ve eğitim yapılandırması saklıdır. `LaneCNN` ağırlıklarına dokunulmadı.

---

## 4. Bağımsız Test Sonuçları (`STOP_v1/test` — 50 Pozitif + 45 Negatif)

Eşik ve tüm ayarlar **yalnızca validation üzerinden sabitlendikten sonra** test seti tek sefer değerlendirildi (`experiments/sign_stop_v1/test_metrics.json`).

| Metrik | Değer |
|---|---|
| **AP50** | **1.0000** |
| **AP75** | **1.0000** |
| **AP80** | **1.0000** |
| **AP85** | **0.9341** |
| **AP50:95** | **0.8426** |
| **Eşik (val PR'dan sabit)** | `0.8371` (`NMS IoU = 0.45`) |
| **TP / FP / FN (IoU 0.50, 1-1 eşleşme)** | **50 / 0 / 0** |
| **Precision / Recall / F1** | **1.0000 / 1.0000 / 1.0000** |
| **Pozitif kare tespiti** | **50 / 50 (%100.0)** |
| **Negatif kare yanlış alarm** | **0 / 45 (%0.0)** |

### Kısmi vs Tam Levha Değerlendirmesi
- **Geometrik sınıflama (`bbox` kare kenarına `≤ 3 px` mesafede):**
  - **Kısmi (kenarda kesilmiş) levhalar:** `23 / 23` doğru tespit (**%100.0**, `0` kaçırma).
  - **Tam levhalar:** `27 / 27` doğru tespit (**%100.0**, `0` kaçırma).
- **Elle görsel kontrol (`experiments/sign_stop_v1/test_50_positives_partial_check.jpg`):** Tüm 50 pozitif kırpma incelendi; üst/sol kenardan belirgin biçimde kesilmiş zor örneklerin (`#31, #32, #36, #39, #41, #46, #49`) tamamı yüksek IoU ile tespit edilmiştir. `#34` geometrik 3 px sınırının hemen dışında kalmasına rağmen üst kenara çok yakın, `#60` ve `#73` ise kenara temas eden neredeyse tam sekizgenlerdir.

### Genelleme Sınırı (Önemli Akademik Not)
- `AP50 = 1.0000` ve `0/45` yanlış alarm sonucu **aynı karton pist, aynı kamera montaj açısı, benzer oda aydınlatması ve az sayıda çekim oturumu** (`2 train / 1 val / 1 test`) üzerinde elde edilmiştir. Farklı arka plan, yeni ışık koşulları, farklı levha mesafeleri/açıları veya pist dışı kırmızı nesnelerde performans düşebilir; yeni oturumlarla doğrulama gereklidir.

### Üretilen Görseller ve Artefaktlar
- Eğitim eğrileri: `experiments/sign_stop_v1/training_curves.png`
- Test PR eğrisi: `experiments/sign_stop_v1/test_pr_curve.png`
- 50 pozitif kısmi/tam kontrol kolajı: `experiments/sign_stop_v1/test_50_positives_partial_check.jpg`
- Test tahmin örnekleri (GT yeşil, tahmin kırmızı): `experiments/sign_stop_v1/test_overlays/` (`8` TP örneği; `0` FN ve `0` FP olduğu için hata karesi oluşmadı)
- Veri & artırma önizlemeleri: `experiments/sign_stop_v1/previews/` (`gt_preview_{train,val,test}.jpg`, `aug_preview_train.jpg`)
- Ham tahminler ve ayarlar: `experiments/sign_stop_v1/test_raw_predictions.json`, `train_config.json`, `history.json`, `test_metrics.json`

---

## 5. Jetson Orin Nano Super Canlı Çift-Model CUDA Entegrasyonu ve Ölçümleri

### Aktif Sistem Doğrulaması ve Yedek
- **Jetson:** `apeacefulduck@192.168.1.188`, depo `~/ML-2026`, sanal ortam `~/otonom-arac/.venv` (`torch 2.13.0+cu132`, GPU `Orin`).
- **Aktif Şerit Checkpoint Farkı:** `rc-web.service` (`zzz-kitkat.conf` drop-in) beklenen `lane_kitkat_224x128_best.pt` yerine **`checkpoints/lane_kitkatv3_224x128_best.pt`** kullanmaktadır (korundu). Önceki çalışan servis `.engine` (TensorRT FP16) yüklerken logda `Model yuklendi (cpu)` yazdırıyordu.
- **Güncellenen Davranış:** `lane_autonomous_web.py` artık varsayılan olarak hem `LaneCNN` hem `SignCNN` modelini **PyTorch FP32 `cuda:0`** üzerinde `.eval()` ve `torch.inference_mode()` ile çalıştırır; parametre ve giriş tensörlerinin `cuda:0` üzerinde olduğunu doğrular ve sessiz CPU fallback yapmaz.
- **Yedek Konumu:** `~/backups/rc_web_pre_stop_20261209/` (`web_rc/`, `systemd/rc-web.service`, `systemd/rc-web.service.d/`, git hash ve status).

### Jetson CUDA Performans Ölçümleri (200 Kare, 30 Isınma, `cuda:0` FP32, Motorlar Kapalı)
Kaynak: `experiments/sign_stop_v1/jetson_benchmark.json` (CUDA event zamanlamalı)

| Senaryo | Kontrol FPS | Lane GPU p50 / p95 | STOP GPU p50 / p95 | Kontrol Döngüsü p50 / p95 | Peak CUDA Bellek (Alloc / Res) | STOP İşlenen / Düşen |
|---|---:|---:|---:|---:|---:|---|
| Şerit Tek Başına (`cuda:0` FP32) | **113.31 FPS** | 2.67 / 2.95 ms | — | 8.77 / 9.42 ms | 17.69 / 28.0 MiB | — |
| İki Model Senkron (`cuda:0` FP32) | **43.04 FPS** | 2.87 / 3.20 ms | 3.91 / 4.30 ms | 22.73 / 24.31 ms | 20.39 / 30.0 MiB | 200 / 0 |
| İki Model Asenkron Gözlem (`cuda:0` FP32, canlı mimari) | **95.86 FPS** | 3.14 / 4.07 ms | 4.32 ms (son) | **10.20 / 12.39 ms** | **26.60 / 34.0 MiB** | 140 / 58 (96 FPS yükte) |

- **Not:** Önceki CPU benchmark ölçümü bu oturumda alınmadığından hızlanma oranı uydurulmamıştır.
- **Karar:** Asenkron `StopSignObserver` (`latest-frame` tek yuvalı kuyruk) ile kontrol döngüsü p95 gecikmesi `12.39 ms` olup `30 FPS` kamera bütçesinin (`33.3 ms`) çok altındadır; çift model önizleme ve sürüşte varsayılan açık kalabilir ve arayüzden tek tıkla kapatılabilir.

### Güvenlik ve Müdahalesizlik Testleri
- **Sahte Seri Port Müdahalesizlik Testi (`ml/signs/test_non_interference.py`):** Aynı 12 karelik şerit çıktısı ve sabit zaman damgalarıyla `STOP kapalı`, `STOP açık (normal)` ve `STOP sahte yüksek skor (0.999)` durumlarında seri porta yazılan komutlar **bire bir aynı** çıktı (`passed=True`, `commands_identical=True`).
- **Mevcut Web/Dataset Birim Testleri:** Jetson üzerinde `unittest test_web_control test_stop_dataset` → **14/14 test geçti**.
- **Canlı CUDA Entegrasyon Duman Testi:** `LaneCNN` (`cuda:0` FP32) + `StopSignObserver` (`cuda:0` FP32), `disabled`/`no_detection`/`error` durum geçişleri, `/stop-obs-config` eşik değişimi ve ham karenin çizimlerle bozulmadığı doğrulandı.

---

## 6. Henüz Ölçülmeyenler (Açık Bildirim)
- `rc-web.service` servisi `sudo` parolası gerektirdiği için bu oturumda yeniden başlatılmadı; yeni dosyalar Jetson'a aktarıldı ve servis yeniden başlatıldığında aktif olacaktır.
- Gerçek fiziksel pist üzerinde hareketli araçla kamera→motor uçtan uca toplam gecikme ve gerçek STOP tabelası önünde canlı web önizleme doğrulaması henüz yapılmadı (fiziksel sürüş kullanıcı tarafından başlatılacaktır).
- FP16 doğruluk karşılaştırması yapılmadı; her iki model FP32 olarak bırakıldı.

---

## 7. Yeniden Çalıştırma, Web Arayüzü ve Geri Dönüş Komutları

- **Web Arayüzü Adresi:** `http://192.168.1.188:8080/` (token: `rc-web.env` içindeki `RC_WEB_TOKEN`)
- **Jetson Servisi Yeniden Başlatma (araç hareketsizken Jetson terminalinde):**
  ```bash
  sudo systemctl restart rc-web.service
  systemctl status rc-web.service --no-pager
  journalctl -u rc-web.service -n 30 --no-pager
  ```
- **Geri Dönüş (Önceki Çalışan Sürüme Dönme — Jetson terminalinde):**
  ```bash
  cp -a ~/backups/rc_web_pre_stop_20261209/web_rc/. "/home/apeacefulduck/Documents/ChatGPT/ml agent/web_rc/"
  sudo cp -a ~/backups/rc_web_pre_stop_20261209/systemd/rc-web.service /etc/systemd/system/
  sudo cp -a ~/backups/rc_web_pre_stop_20261209/systemd/rc-web.service.d /etc/systemd/system/
  sudo systemctl daemon-reload
  sudo systemctl restart rc-web.service
  ```
