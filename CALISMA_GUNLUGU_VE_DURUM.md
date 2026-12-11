# Çalışma Günlüğü ve Güncel Durum (Agent Devir Kaydı)

**Son güncelleme:** 29 Kasım 2026, 01:59 (TR)  
**Ana referans doküman:** `AGENT_OTONOM_RC_ARAC_PROJE_BAGLAMI.md` (kesin akademik ve mimari kararlar için her zaman önce bu dosyayı oku).  
**Bu dosyanın amacı:** Farklı oturumlarda veya farklı AI agent'larla çalışırken yapılan işlemleri, dosya konumlarını, görsel/teknik bulguları ve kalınan adımı güncel tutmak.

---

## 1. Güncel Dosya Yapısı (`c:\Users\Tahaa\OneDrive\Belgeler\machine learning`)

- `README.md` — GitHub depo vitrini (blok şema, donanım özeti, pilot sonuçlar ve hızlı başlangıç).
- `docs/system_block_diagram.svg` — Sistem ve güç dağılımı blok şeması.
- `AGENT_OTONOM_RC_ARAC_PROJE_BAGLAMI.md` — Projenin ana referans dokümanı.
- `CALISMA_GUNLUGU_VE_DURUM.md` — Bu dosya (oturum bazlı ilerleme ve devir günlüğü).
- `AKADEMIK_SUNUM_VE_DENEY_RAPORU.md` — Sunum ve rapor için veri seti, split, eğitim eğrileri ve test metrikleri kaydı.
- `tools/labeling/lane_labeler.py` — Şerit takibi `(x, y)` hedef nokta etiketleme aracı (Python/OpenCV).
- `data/lane/zips/` — Google Drive'dan indirilen 13 adet orijinal `.zip` arşivi (yedek olarak taşındı).
- `data/lane/raw/` — Açılmış ham pilot görüntüler (13 oturum klasörü, toplam **458 adet** `1280×720` `.jpg`).
- `data/lane/annotations/etiketler.csv` — Etiketleme sonrası oluşacak hedef nokta CSV dosyası (`image_path,session_id,x,y,width,height,status`).

---

## 2. Şerit Takibi Pilot Veri Envanteri (29 Kasım 2026)

| # | Oturum Klasörü | Kare Sayısı | İlk Kare | Orta Kare | Son Kare |
|---:|---|---:|---|---|---|
| 1 | `sagdan` | 29 | `frame_000001.jpg` | `frame_000015.jpg` | `frame_000029.jpg` |
| 2 | `session_20261129_011134_411806` | 84 | `frame_000001.jpg` | `frame_000043.jpg` | `frame_000084.jpg` |
| 3 | `session_20261129_011226_227004` | 44 | `frame_000001.jpg` | `frame_000023.jpg` | `frame_000044.jpg` |
| 4 | `session_20261129_011254_067547` | 42 | `frame_000001.jpg` | `frame_000022.jpg` | `frame_000042.jpg` |
| 5 | `session_20261129_011347_545424` | 30 | `frame_000001.jpg` | `frame_000016.jpg` | `frame_000030.jpg` |
| 6 | `session_20261129_011410_505457` | 33 | `frame_000001.jpg` | `frame_000017.jpg` | `frame_000033.jpg` |
| 7 | `session_20261129_011441_551083` | 36 | `frame_000001.jpg` | `frame_000019.jpg` | `frame_000036.jpg` |
| 8 | `session_20261129_011639_395913` | 39 | `frame_000001.jpg` | `frame_000020.jpg` | `frame_000039.jpg` |
| 9 | `session_20261129_011706_389454` | 20 | `frame_000001.jpg` | `frame_000011.jpg` | `frame_000020.jpg` |
| 10 | `session_20261129_011732_194202` | 22 | `frame_000001.jpg` | `frame_000012.jpg` | `frame_000022.jpg` |
| 11 | `session_20261129_012040_718698` | 32 | `frame_000001.jpg` | `frame_000017.jpg` | `frame_000032.jpg` |
| 12 | `session_20261129_012115_743653` | 22 | `frame_000001.jpg` | `frame_000012.jpg` | `frame_000022.jpg` |
| 13 | `session_20261129_012132_165139` | 25 | `frame_000001.jpg` | `frame_000013.jpg` | `frame_000025.jpg` |
| | **Toplam** | **458** | | | |

---

## 3. Görsel İnceleme Bulguları (Her Oturumdan Baş / Orta / Son = 39 Kare)

1. **Pist ve Kontrast:** Siyah mat karton zemin üzerine sağ ve sol kenarda kalın beyaz bantlar kullanılmış; kontrast çok iyi ve şerit sınırları net seçiliyor.
2. **Arka Plan ve ROI (Kırpma):** Görüntünün üst ~%20–25 kısmında mobilya ayakları, parke ve halı kenarı görünüyor. Ancak virajlarda ilerideki beyaz şerit çizgisi üst kenara oldukça yaklaşıyor. Bu yüzden çok agresif üst kırpma yapılmamalı (üstten en fazla %15–20 kırpma veya kırpmadan doğrudan küçültme seçenekleri değerlendirilmeli).
3. **Sürüş Çeşitliliği:** Düz gidiş (sağ/sol/orta konumlar) ve 2 virajın giriş/orta/çıkış açıları pilot sette temsil ediliyor.
4. **Sorunlu / Temizlenmesi Gereken Kareler:**
   - **Pist içi kablo:** `session_20261129_012040_718698` (`frame_000017.jpg`) ve `session_20261129_012132_165139` (`frame_000001.jpg`, `frame_000025.jpg`) karelerinde pistin ortasında siyah kablo bulunuyor. Bu oturumlardaki kablolu kareler pilot eğitimden elenmeli veya `skip` olarak işaretlenmeli.
   - **Pist dışı nesneler:** Bazı karelerde pistin hemen dışında beyaz mouse, pembe saplı bıçak ve bant rulosu görünüyor. Şerit dışında kaldıkları için acil engel değiller ama sonraki ana çekimde pist çevresinin temiz tutulması önerilir.
   - **Şerit kaybı / aşırı yakın viraj kareleri:** Bazı son/orta karelerde (ör. `session_20261129_011732_194202/frame_000022.jpg`, `session_20261129_012040_718698/frame_000032.jpg`, `session_20261129_012115_743653/frame_000012.jpg`) araç çizgiye çok yaklaştığı için şerit geometrisi belirsizleşiyor. Etiketleme aracında bu kareleri kolayca atlamak (`skip`) için ayrı bir durum kodu tutulacak.

---

## 4. Kalınan Yer ve Sıradaki Adımlar

- **Tamamlanan:**
  - `AGENT_OTONOM_RC_ARAC_PROJE_BAGLAMI.md` ana referans olarak benimsendi.
  - 13 zip arşivi `data/lane/raw/` altına açıldı, orijinal zip'ler `data/lane/zips/` altına taşındı.
  - Her oturumdan baş/orta/son 3'er kare (toplam 39 kare) görsel olarak incelendi.
  - `tools/labeling/lane_labeler.py` etiketleme aracı yazıldı (`Sol Tık` ile kaydet+ilerle, `S` ile skip, `Z` ile geri al, `G` ile rehber çizgi, kaldığı yerden devam destekli).
  - **458/458 pilot kare etiketlendi** (`data/lane/annotations/etiketler.csv`): **340 `ok`**, **118 `skip`**. Ortalama `x=432.3`, `y=415.8` (`1280×720` piksel uzayı).
  - **Oturum bazlı bölme (`ml/lane/split.py`) çalıştırıldı:** `Train: 226 (8 oturum)`, `Val: 56 (3 oturum)`, `Test: 58 (2 oturum)` (`data/lane/splits/`).
  - **Sıfırdan PyTorch Şerit CNN kodları yazıldı:** `ml/lane/dataset.py`, `ml/lane/model.py` (`LaneCNN`), `ml/lane/train.py`.
  - **Pilot Baseline (`Deney 1`) eğitildi ve test edildi:** `175,406` parametre, en iyi epoch `15` (`val_loss=0.026046`). Test (`58` kare): `x_mae=65.75px`, `y_mae=38.16px`, `euclid_mean=80.00px`, `euclid_median=58.69px`, `euclid_p90=156.49px`, `rmse=99.57px`. Sonuçlar `AKADEMIK_SUNUM_VE_DENEY_RAPORU.md` içine işlendi.
  - **`dataset.py` RAM önbellekleme eklendi** ve **Deney 2 (`224×128`, `80 epoch`)** çalıştırıldı: en iyi epoch `19` (`val_loss=0.025358`). Test (`58` kare): `x_mae=39.28px` (%40.3 iyileşme), `y_mae=24.75px`, `euclid_mean=51.24px`, `euclid_median=37.20px`, `euclid_p90=113.69px`, `rmse=69.76px`.
  - **Jetson veri toplama script'i doğrulandı ve güncellendi:** `/home/apeacefulduck/otonom-arac/data_collection/collect_data.py` (kopyası depoda `tools/capture/collect_lane_data.py`; oturum başında özel isim sorma desteği eklendi).
  - **14 yeni oturum (`511` kare) eklendi ve etiketlendi:** `raw_videos` taşındı, tekrarlayan `sagdan (1)` silindi. Toplam **27 oturum, `969` kare** (`674 ok`, `295 skip`). `lane_labeler.py` içine `OTURUM` rozeti eklendi ve geri dönüş (`Z`) navigasyonu düzeltildi.
  - **Deney 3 (`674 ok`, `224×128`, `80 epoch`) çalıştırıldı:** `Train: 426`, `Val: 141`, `Test: 107`. Testte `karsisoldan` (`19.1 px` medyan) ve `011410` (`28.2 px` medyan) çok başarılı; `ortaviraj` ve `virajsol` ilk karelerindeki merkez etiket tutarsızlığı nedeniyle genel ortalama `145.27 px` çıktı (model virajda doğru yöne dönüyor).
  - **Etiketler düzeltildi ve Deney 3 (Revize) çalıştırıldı (`673 ok` — Train `466`, Val `101`, Test `106`):** `x_mae: 138.13 → 79.60 px` (%42.4 ↓), `y_mae: 28.65 → 19.75 px` (%31.1 ↓), `euclid_mean: 145.27 → 86.43 px` (%40.5 ↓), `euclid_median: 75.52 → 48.44 px` (%35.9 ↓). `ortaviraj` medyanı `234.0 → 70.1 px`, `virajsol` medyanı `253.7 → 96.0 px` iyileşti.
  - **Gerçek RC araç viraj çıkış + gece verileri eklendi ve Deney 4 eğitildi (`1601` işlenmiş → `933 ok`, `668 skip`):** `viraj1` (`141 ok`, `x: 46..1261`) + `viraj1gece` (`119 ok`, `x: 52..1187`). Split: `Train: 603`, `Val: 189`, `Test: 141`. Test (`141` viraj ağırlıklı kare): `x_mae=90.09px`, `y_mae=40.03px`, `euclid_mean=107.14px`, `euclid_median=84.54px`. Varsayılan checkpoint `lane_exp4_full_224x128_best.pt` olarak güncellendi.
  - **Jetson Orin Nano gerçek zamanlı pist sürüşleri ve telemetri analizi (`logs/jetson_auto_*`, 13 oturum / `17.510` kare / `~763.6 s`):** PyTorch CPU üzerinde ortalama **`11.1–13.5 ms`** çıkarım süresi ve **`21.0–28.4 FPS`** uçtan uca hız elde edildi. EMA (`alpha=0.45`) + PD (`kp=3.5, kd=1.2`, `base_pwm=62`, `min_inner_pwm=0`) güncellemesi (`200123`, `99.1 s`), önceki ters PWM'li uzun sürüşe (`193452`, `134.4 s`) göre yön değişim salınımını `2.11/s → 1.57/s` (%25.6 ↓), kareler arası PWM sıçramasını `5.51/4.41 → 3.71/3.38` seviyesine indirdi (`AKADEMIK_SUNUM_VE_DENEY_RAPORU.md` Bölüm 5'e işlendi).
  - **Deney 5 — Gelişmiş Veri Artırma (`lane_exp5_aug_224x128`, `933 ok` aynı split):** `ml/lane/dataset.py` içine affine kaydırma/döndürme (`±12% x`, `±8°`), sentetik gölge ve bölgesel cutout eklendi. Test (`141` kare): `x_mae: 90.09 → 82.56 px`, `euclid_mean: 107.14 → 98.84 px`, `euclid_median: 84.54 → 75.26 px`, `p90: 206.44 → 190.92 px`, `rmse: 136.17 → 119.98 px` (tüm metriklerde iyileşme). `runtime/jetson/lane_autonomous.py` varsayılan checkpoint'i `lane_exp5_aug_224x128_best.pt` olarak güncellendi.
  - **Deney 6 — Manuel `virajici2` + `virajgercek` eklendi ve eğitildi (`lane_exp6_manual_224x128`, `1.197 ok`):** Tamamı manuel etiketli `virajici2` (`141 ok`) ve `virajgercek` (`122 ok`) eklendi; split `Train: 813 (20 oturum)`, `Val: 200 (4 oturum)`, `Test: 184 (6 oturum)`. Test (`184` kare): `x_mae=91.31px`, `y_mae=27.81px`, `euclid_mean=102.21px`, `euclid_median=56.51px`, `p90=247.43px`, `rmse=146.45px`. Jetson varsayılan checkpoint'i `lane_exp6_manual_224x128_best.pt` olarak güncellendi.
  - **Deney 6 Sonrası Pist Analizi ve Arayüz Güncellemesi (1 Aralık 2026):** Gerçek pistte viraj dışına taşma gözlendi; `etiketler.csv` denetiminde %50.3 `skip` (viraj kurtarma karelerinin elenmesi), sol/sağ dengesizliği (`678` sol vs `302` sağ) ve `y` dağılım tutarsızlığı (`181–713 px`) tespit edilerek `AKADEMIK_SUNUM_VE_DENEY_RAPORU.md` Bölüm 6'ya işlendi.
  - **Pilot v2 Seti ve 3 Durumlu Etiketleme / Analiz Kayıt Altyapısı (1 Aralık 2026):**
    - `data/lane/pilot_v2/raw` altına mevcut oturumlardan dengeli `477` kare (`9` oturum) oluşturuldu; `tools/labeling/lane_labeler.py` içine `ok` / `no_target` (`K`) / `skip` (`S`) ve `y=60%` rehber bandı eklendi.
    - `ml/lane/model.py`, `split.py`, `dataset.py`, `train.py` dosyalarına `ok` / `no_target` (maskeli koordinat loss + `BCEWithLogitsLoss`) / `skip` desteği eklendi (geriye dönük 2 çıkışlı uyumluluk korundu).
    - `runtime/jetson/lane_autonomous.py` içine güvenli başlatma (`DURDURULDU`), kamera+model hazırlık kontrolü, tıklanabilir `START`/`STOP`/`MUDAHALE (M)`/`CIKIS` paneli, sınırlı kuyruklu ayrı thread'de gerçek zamanlı süreli video kaydı (`BoundedVideoRecorder`), ham+yumuşatılmış hedef çizimi, `telemetry.csv` ve checkpoint SHA-256 hash'li `session.json` paketi eklendi.
    - **Çalıştırılan doğrulamalar (Windows, sentetik veri):** Tüm değiştirilen dosyalarda `py_compile` hatasız geçti; `verify_pipeline.py` ile mevcut 2 çıkışlı `lane_exp6_manual_224x128_best.pt` yüklemesi (`has_validity_head=False`), 3 çıkışlı `ok`/`no_target`/`skip` eğitim/eval adımı, `MUDAHALE` butonunun sürüş başlatmaması ve `BoundedVideoRecorder` video yazma + `cv2.VideoCapture` geri okuma testi (`15` kare, `0.6 s`, `mp4v`, `drop=0`) doğrulandı.
  - **Deney 7 — Pilot v2 Eğitimi ve Bağımsız Test (`lane_pilot_v2_3out_224x128_best.pt`, 1 Aralık 2026):**
    - `477` pilot kareden `378` kullanılabilir kare (`315 ok`, `63 no_target`, `99 skip` hariç): `Train: 262 (209 ok / 53 no_target)`, `Val: 56 (49 ok / 7 no_target)`, `Test: 60 (57 ok / 3 no_target)`.
    - En iyi epoch `50` (`best_val_loss=0.047455`). Test (`60` kare): `x_mae=115.80px`, `y_mae=21.64px`, `euclid_mean=123.00px`, `euclid_median=95.14px`, `validity_acc=0.9500`, `validity_tpr=0.9649`, `validity_tnr=0.6667` (`karsisoldan` medyan `45.92px`, `karsivirajsol` medyan `121.67px`).
  - **Kontrol Güvenliği ve GPU Eğitim Ortamı Güncellemesi (1 Aralık 2026):**
    - `.venv` içine `torch 2.14.1+cu126` kuruldu; **NVIDIA GeForce GTX 1650** üzerinde `batch_size=32` CUDA duman testi doğrulandı. `ml/lane/train.py` varsayılan `batch_size=32` (+ OOM'da `16`'ya düşüş) ve GPU cihaz adı yazdırmayla güncellendi.
    - `runtime/jetson/lane_autonomous.py`: Geçersiz hedef karesi (`not target_valid`) EMA'ya ve kontrolcüye alınmaz; ilk geçersiz karede anında `X` gönderilir, `invalid_streak` yalnızca kilitli `HEDEF_KAYBI` geçişini belirler; yeniden başlatmada (`START`/`SPACE`) EMA/türev geçmişi sıfırlanır; `telemetry.csv`'de hesaplanan (`calc_cmd`) ve gerçekten gönderilen (`cmd_sent`) komutlar ayrı tutulur (`py_compile` + dashboard render testi geçti).
  - **Deney 8 — Kısmi v2 Etiketlerle CUDA Eğitimi (`lane_v2_3out_224x128_best.pt`, 1 Aralık 2026):**
    - `etiketler_v2.csv` (`1.997` işaretli → `1.228` kullanılabilir: `1.065 ok`, `163 no_target`, `769 skip`): `Train: 812 (678 ok / 134 no_target)`, `Val: 202 (193 ok / 9 no_target)`, `Test: 214 (194 ok / 20 no_target)`.
    - **GTX 1650 (`batch_size=32`, `80 epoch`):** En iyi epoch `34` (`best_val_loss=0.039774`). Test (`214` kare): `x_mae=111.14px`, `y_mae=31.30px`, `euclid_mean=121.00px`, `euclid_median=78.24px`, `validity_acc=0.9673`, `validity_tpr=1.0000`, `validity_tnr=0.6500`.
    - **Jetson Ortam Kaydı:** Jetson deposu `~/ML-2026` (`192.168.1.188`), PyTorch `.venv` yolu `~/otonom-arac/.venv/bin/activate` (alternatif `~/otonom-rc/.venv/bin/activate`) olarak doğrulandı ve `AGENT_OTONOM_RC_ARAC_PROJE_BAGLAMI.md` içine kalıcı olarak işlendi.
  - **Kullanıcı Kararı (1 Aralık 2026, 06:57):** Kullanıcı etiketlerin kalitesinden memnun kalmadığı için son model (`Deney 8`) iptal edilecek; bir sonraki oturumda eski veri setleri temizlenip daha net yeni fotoğraflarla sıfırdan veri seti ve model eğitimi yapılacak (bugün silme/eğitim işlemi yapılmadı).
  - **`track_v2` Geçişi ve Altyapı Hazırlığı (1 Aralık 2026, 21:50):**
    - Yeni geniş ve yuvarlatılmış virajlı pist (`track_v2`) için `data/lane/track_v2/{raw,raw_videos,annotations,splits,metadata}` klasörleri oluşturuldu; `.gitignore` içindeki raw/video kuralları çok seviyeli alt klasörleri ve `.mp4` dosyalarını kapsayacak şekilde güncellendi.
    - `runtime/jetson/lane_autonomous.py` kontrol adımı `LaneControlTracker` sınıfına ayrıldı: `paused` durumundayken `invalid_streak` birikmesi ve `START` anında `HEDEF_KAYBI` kilidine düşme olasılığı giderildi; `--track-version` CLI seçeneği ve `session.json` kaydı eklendi.
    - `tools/capture/collect_lane_data.py` depo kökünü doğru çözecek şekilde (`parent.parent.parent`) düzeltildi; `--track-version`, `--lighting`, `--direction`, `--camera-mount`, `--source`, `--no-v4l2` ve `metadata/<session_id>.json` desteği eklendi. Ayrıca motor/ESP32 olmadan elle sürükleyerek kayıt alabilmek için tıklanabilir `START`/`STOP`/`REHBER`/`CIKIS` panelli `tools/capture/collect_lane_gui.py` eklendi.
    - `tools/labeling/lane_labeler.py` ve `ml/lane/split.py` içine `--track-version` desteği; `ml/lane/dataset.py` ve `ml/lane/train.py` içine ilk deneylerde ağır affine/cutout ayarlarını otomatik devralmayı önleyen `--aug-profile` (`none` / `basic` / `heavy`, varsayılan `basic`) eklendi.
    - **Doğrulama (Windows sentetik test):** `py_compile`, `LaneControlTracker` durum makinesi sentetik testi, `LaneTargetDataset` augmentation profil testleri ve tüm CLI `--help` kontrolleri geçti (`torch 2.14.1+cu126`, `NVIDIA GeForce GTX 1650` CUDA doğrulandı). Fiziksel pist sürüşü henüz yapılmadı.
  - **`track_v2` İlk Veri Seti ve Deney 9 Eğitimi/Testi (1 Aralık 2026, 23:42):**
    - Jetson'dan gelen `track_v2` kayıtları (`v2_aydinlik_elle_01`: `709` kare, `v2_aydinlik_elle_01_test`: `270` kare) tamamen etiketlendi (`data/lane/track_v2/annotations/etiketler.csv`, `979` kare: `559 ok`, `22 no_target`, `398 skip`; `y` ort. `431.9 px`, std `5.0 px`).
    - `data/lane/track_v2/splits/` oluşturuldu (`train: 306`, `val: 68` bitişik blok, `test: 207` ayrı oturum `v2_aydinlik_elle_01_test`).
    - **Deney 9 (`lane_track_v2_exp1_224x128_best.pt`, `GTX 1650 CUDA`, `aug_profile=basic`, `80 epoch`):** En iyi epoch `68` (`best_val_loss=0.041427`). Bağımsız test (`207 ok`): `x_mae=111.03 px`, `y_mae=10.63 px`, `euclid_mean=112.49 px`, `euclid_median=86.72 px`, `p90=252.22 px`, `rmse=142.19 px`, `TP=207 / FN=0` (`no_target` yok).
  - **`track_v2` İki Aşamalı Eğitim ve Karşılaştırma (2 Aralık 2026, 01:35):**
    - `ml/lane/train.py` içine `--init-ckpt` seçeneği eklendi; `etiketler.csv` yeniden okunarak `splits_stage1/` ve `splits_stage2/` oluşturuldu (`v2_aydinlik_elle_01_test` test olarak tamamen dışarıda tutuldu).
    - **Aşama 1 (`lane_track_v2_stage1_224x128_best.pt`, `lr=0.001`, `80 epoch`):** `euclid_mean=123.23 px`, `euclid_median=94.58 px`, `x_mae=121.88 px`, `y_mae=9.65 px`.
    - **Aşama 2 (`lane_track_v2_stage2_224x128_best.pt`, `--init-ckpt` ile devam, `lr=0.0002`, `60 epoch`, %50 replay):** `euclid_mean=87.76 px`, `euclid_median=70.13 px`, `x_mae=86.77 px`, `y_mae=6.61 px`, `p90=203.76 px`, `rmse=111.63 px` (Aşama 1'e göre ortalama/medyan hatada %25.9–28.8 iyileşme).
  - **Sıfırdan Yeniden Etiketlenen `track_v2` Modeli — Deney 11 (2 Aralık 2026, 03:06):**
    - `lane_labeler.py` içindeki OneDrive dosya kilidi (`PermissionError`) yeniden deneme mekanizmasıyla giderildi.
    - `1.600` kare sıfırdan yeniden etiketlendi; `splits_v2_relabel/` (`train: 547`, `val: 121`, `test: 191`) oluşturuldu.
    - **Deney 11 (`lane_track_v2_relabel_224x128_best.pt`, `GTX 1650 CUDA`, `lr=0.001`, `80 epoch`, `aug_profile=basic`):** En iyi epoch `36`. Ayrı test oturumunda (`191 ok`): `x_mae=67.19 px`, `y_mae=7.67 px`, `euclid_mean=68.87 px`, `euclid_median=55.35 px`, `p90=135.68 px`, `rmse=89.54 px`.
  - **Gözden Geçirilmiş `track_v2` Seti — Deney 12 (3 Aralık 2026, 03:27):**
    - `etiketler.csv` gözden geçirildi (`838 ok`, `762 skip`, `0 no_target`); `splits_v2_review/` (`train: 532`, `val: 118`, `test: 188`) oluşturuldu.
    - **Deney 12 (`lane_track_v2_review_224x128_best.pt`, en iyi epoch `28`):** Aynı `188` test karesinde `x_mae=89.77 px`, `y_mae=11.72 px`, `euclid_mean=92.33 px`, `euclid_median=72.77 px` (Deney 11 aynı `188` karede `euclid_mean=65.85 px`, `euclid_median=47.01 px`).
  - **KitKat Modeli Fiziksel Pistte Tam Tur Ayarları (4 Aralık 2026, 04:07):**
    - `checkpoints/lane_kitkat_224x128_best.pt` ile aracın pisti komple aldığı ilk çalışan parametre seti kaydedildi:
      - `base_pwm=55`, `turn_boost=75`, `kp=10`, `kd=1.2`, `ema_alpha=0.7`, `deadband=0.04`, `corner_slowdown=0`, `min_corner_scale=0.6`, `min_outer_pwm=130`, `min_inner_pwm=-80`.
    - Not: `base_pwm=55` kalkışta hafif itme gerektirdi; düz yoldaki sağ-sol salınımı ve ani tepkileri yumuşatmak için sonraki ince ayar önerisi `base_pwm=62`, `ema_alpha=0.45-0.50`, `kp=6.5-7.5`, `deadband=0.06`.
- **Şu anki adım (Sırada / Açık Kalan İşler):**
  1. Ek `track_v2` eğitim/val oturumları (sağ/sol viraj kurtarma, düşük ışık ve `no_target` test oturumu dahil) toplanarak gerçek oturum-bazlı `val` ve `TNR` ölçümü.
  2. `lane_track_v2_exp1_224x128_best.pt` ile Jetson üzerinde fiziksel `track_v2` pist testi (`--ckpt checkpoints/lane_track_v2_exp1_224x128_best.pt --track-version track_v2`).
  3. **Jetson donanım doğrulaması (açık):** Jetson üzerinde encoder codec desteği, kayıt açık vs kapalı kontrol döngüsü FPS/gecikme karşılaştırması ve kameradan motora uçtan uca gecikme ölçümü.
  4. **İkinci paralel kol:** Tabela CNN'i (`SignCNN` — `STOP` ve `Yaya geçidi` sınıf + bbox) veri toplama, etiketleme ve sıfırdan eğitim (`P2`).


---

## 5. 9 Aralık 2026 — STOP Tabelası `SignCNN` Eğitimi, Testi ve Jetson Çift-Model CUDA Entegrasyonu

- **Veri Doğrulama (`STOP_v1`):** `549/549` SHA256, `1280×720` boyut, kutu sınırı ve oturum ayrımı **0 hata** ile doğrulandı (`train: 268+126`, `val: 30+30`, `test: 50+45`).
- **Eğitim (Windows GTX 1650 CUDA):** `ml/signs/` altında sıfırdan `SignCNN` (`526.350` param, `stride=8`, `384×216`, anchor-free, `num_classes` ayarlanabilir) eğitildi. En iyi epoch `56`, `val_AP50=1.0000`, `val_AP50:95=0.8773`, val PR eşiği `0.8371`. Checkpoint: `checkpoints/sign_stop_v1_384x216_best.pt`.
- **Bağımsız Test:** `AP50=1.0000`, `AP50:95=0.8426`, `TP=50 / FP=0 / FN=0`, `50/50` pozitif (`23/23` kısmi, `27/27` tam), `0/45` negatif yanlış alarm.
- **Jetson Entegrasyonu ve Ölçümler:** Checkpoint ve `ml/signs/` Jetson'a aktarıldı (SHA256 doğrulandı). Yedek `~/backups/rc_web_pre_stop_20261209/` altına alındı. `lane_autonomous_web.py`, `web_control.py` ve `live_page.html` güncellenerek hem `LaneCNN` (`lane_kitkatv3_224x128_best.pt`) hem `SignCNN` `cuda:0` FP32 üzerinde asenkron görsel gözlem moduna geçirildi.
  - Müdahalesizlik testi (`test_non_interference.py`) ve `14/14` mevcut web/dataset testi geçti.
  - Jetson `cuda:0` FP32 benchmark (200 kare): Lane tek başına `113.31 FPS`, Lane + Asenkron STOP `95.86 FPS` (`10.20/12.39 ms` p50/p95, `26.6 MiB` alloc).
- **Kalan Kullanıcı Adımı:** Jetson'da `sudo systemctl restart rc-web.service` çalıştırılıp `http://192.168.1.188:8080/` üzerinden canlı önizleme ve gözetimli pist kontrolü yapılacak. Rapor: `experiments/sign_stop_v1/STOP_DENEY_RAPORU.md`.
- **STOP'ta Anında Durma Eklendi (04:05):** Kullanıcı isteğiyle `ml/signs/stop_action.py` (`StopActionController`) eklenip Jetson `web_rc` dosyalarına entegre edildi (varsayılan: görür görmez `X` + `STOP_TABELASI` kilitli duruş + `START` sonrası `4 sn` cooldown; web arayüzünden `3 sn`/`5 sn` süreli durma veya yalnızca gözlem moduna tek tıkla geçiş). `test_stop_action.py` + `14/14` Jetson web testi geçti.

---

## 6. 9 Aralık 2026 (Akşam) — Yaya Geçidi (`crosswalk`) `SignCNN` Eğitimi, Testi ve Jetson Hazırlığı

- **Veri Seti (`crosswalk_ready_20261209/data.yaml`):** Tek sınıf `crosswalk` (YOLO formatı, boş `.txt` dosyaları geçerli negatif). Hazır bölümler korundu: `train: 209 pozitif + 181 negatif (390)`, `validation: 29 + 18 (47)`, `test: 50 + 28 (78)`; tüm kareler `1280×720`.
- **Mimari & Eğitim (Windows GTX 1650 CUDA):** Sıfırdan `SignCNN` (`526.350` param, `stride=8`, pretrained yok). Uzak/üst kenardaki ince (`28–48 px`) yaya geçitlerini korumak için üstten kırpma yapılmadan **`512×288`** (`scale=0.4`, `64×36` ızgara) seçildi; yatay aynalama (`hflip=True`) + parlaklık/kontrast/HSV/hareket bulanıklığı uygulandı. `batch_size=8` (OOM oluşmadı), `AdamW (lr=1e-3)` + `CosineAnnealingLR`, en iyi epoch **`56`** (74. epoch erken durdurma, `891.6 s`).
- **Validation Eşik & NMS Seçimi:** Geniş yaya geçidi kutularındaki yan yana çift tahminleri bastırmak için validation üzerinde `nms_iou=0.20` ve `conf_thresh=0.20` seçildi (`val_neg_max=0.1182`, `val_pos_min=0.2186`, `val_AP50=0.9942`, `val_AP50:95=0.5217`, `val P=0.9655 / R=0.9655 / F1=0.9655`, `0/18` boş pist yanlış alarm, `10/10` ilk giriş tespiti). Checkpoint: `checkpoints/sign_crosswalk_v1_512x288_best.pt` (`SHA256: 6381aff81068ca95a6744bbfe297823a9b10ab38f94ff5d1b9787b826efc2619`).
- **Bağımsız Test (`50` pozitif + `28` negatif):** `mAP50 = 0.7938`, `mAP50:95 = 0.3277`, `AP75 = 0.1953`, `Precision = 0.8261`, `Recall = 0.7600`, `F1 = 0.7917` (`TP=38 / FP=8 / FN=12`, IoU 0.50). **Negatif yanlış alarm: `0 / 28` (%0.0).** Aşama bazlı tespit (IoU≥0.50): İlk giriş `10/14` (`4` kaçırma), Belirgin görünüş `14/16` (`2` kaçırma), Kadrajdan çıkış `14/20` (`6` kaçırma). Not: `8` FP'nin tamamı boş pistte değil, pozitif karelerdeki `IoU < 0.50` konum kaymasıdır; eşik üstü kutu üretilen pozitif kare oranı `46/50` (%92.0).
- **Jetson Hazırlığı:** `ml/signs/runtime_observer.py` içine `CrosswalkObserver` (yalnızca görsel gözlem, sürüşe müdahalesiz) ve `ml/signs/benchmark_jetson.py` içine `--crosswalk-ckpt` üçlü-model CUDA benchmark desteği eklendi (`test_stop_action` 5/5 geçti, `CrosswalkObserver` PC CUDA duman testi geçti). SSH (`192.168.1.188:22`) zaman aşımına uğradığı için Jetson entegrasyonu, gerçek üçlü FPS ölçümü ve saha testi beklemededir; kullanıcıya Jetson agent promptu verildi.
