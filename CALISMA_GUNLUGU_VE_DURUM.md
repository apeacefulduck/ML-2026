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
- **Şu anki adım (Sırada):**
  1. İkinci paralel kol: Tabela CNN'i (`SignCNN` — `STOP` ve `Yaya geçidi` sınıf + bbox) için veri toplama, etiketleme ve sıfırdan eğitim (`P2`).
  2. Şerit sürüşünde gerekirse yüksek FPS'li sağ viraj (`SAG`) ve orta hız ince ayarı (`base_pwm` / `deadband`) ile son pist doğrulaması.
