# Otonom RC Araç — Ana Proje Bağlamı ve Agent Devir Dokümanı

**Güncelleme:** 29 Kasım 2026, Türkiye saati 01.40  
**Proje:** Kocaeli Üniversitesi, Makine Öğrenmesi dersi, 2026–2027 güz dönemi  
**Ekip:** Taha Akbulut, Mert Uzun  
**Belgenin işlevi:** Yeni bir AI agent'ın projeyi baştan anlaması, mevcut uygulamayı sürdürmesi, daha önce alınmış kararları koruması ve doğrulanmamış bilgileri gerçek kabul etmemesi için tek ana referans.

Bu belge, 26 Ekim 2026 tarihli `otonom_rc_arac_proje_baglamı.md` dosyasını ve 22 Ekim–29 Kasım arasındaki erişilebilir proje sohbetlerini birleştirir. İlk proje öneri formunun içeriği eski bağlam belgesinde aktarıldığı şekliyle korunmuştur; formun orijinal DOCX dosyası ve güncel kaynak kodlarının tamamı bu derleme sırasında doğrudan erişilebilir değildir. Bu nedenle eksik kod, pin, eşik, dosya yolu veya test sonucu uydurulmamıştır.

## 0. Agent için okuma ve çalışma kuralları

- **[KESİN]**: Kullanıcıların açıkça belirlediği veya önceki bağlam dosyasına kesin karar olarak yazılmış gereksinim.
- **[TEST]**: Sohbette bir test çıktısı ya da kullanıcının test bildirimi bulunan durum. Bir alt bileşenin çalışması tüm sistemin çalıştığını kanıtlamaz.
- **[GÜNCEL SORUN]**: Son erişilebilir konuşmalarda görülen ve çözüldüğüne dair kanıt bulunmayan durum.
- **[PLAN]**: Önceden konuşulmuş sonraki adım veya amaç; tamamlandığı anlamına gelmez.
- **[ÖNERİ]**: Bu dokümanın derlenmesi sırasında eklenen teknik yol haritası; onaylanmış karar değildir.
- **[AÇIK]**: Doğrulanmamış, henüz kararlaştırılmamış veya son kaynak kodundan kontrol edilmesi gereken konu.

Yeni değişiklik yapmadan önce güncel repository/dosya ağacını, son çalışan firmware'i, seri protokolü ve fiziksel bağlantıları incele. Bu belge ile mevcut kod çelişirse farkı raporla; kullanıcı açıkça değiştirmedikçe akademik gereksinimleri koru. Bir test yapılmadan başarılı olduğunu söyleme. Pin veya güç topolojisini tahmin ederek kod/kablolama değiştirme. Mevcut çalışan sürümü koru, değişiklikleri küçük ve test edilebilir aşamalara ayır. Öğrenme sürecini destekle; yalnızca kod verme, özellikle ML bileşenlerinde giriş, etiket, çıktı, loss ve değerlendirme mantığını da anlat. Kullanıcı Windows PowerShell, Jetson Ubuntu terminali ve Arduino IDE arasında çalışıyor; komutun hangi ortamda çalıştırılacağını belirt.

## 1. Projenin amacı ve sınırları

[KESİN] Proje, kendi üretilen veri setleriyle sıfırdan eğitilmiş CNN modelleri kullanan, fiziksel bir RC araç prototipidir. Araç bir karton test pistinde kamera görüntüsünden şeridi izlemeli, iki trafik işaretini algılamalı ve önündeki engelde güvenli biçimde durmalıdır.

Nihai görevler:

1. Şeridin iki sınırını içeren kamera görüntüsünden izlenecek hedef noktayı tahmin etmek ve aracın şerit boyunca ilerlemesini sağlamak.
2. **DUR (STOP)** tabelasını algılamak ve aracı durdurmak.
3. **Yaya geçidi** tabelasını algılamak ve aracın hızını azaltmak.
4. Mesafe sensörüyle öndeki fiziksel engeli tespit etmek; ESP32 üzerinde, Jetson'dan bağımsız güvenlik kararı vermek.
5. Tabela ve engellerin konumları değiştirildiğinde ezberlenmiş pist koordinatlarına değil, anlık ölçüm ve görüntüye göre tepki vermek.
6. Sistemin öğrenme performansını, gerçek zamanlı çalışmasını ve fiziksel pistteki davranışını deneysel olarak göstermek.

### Proje ne değildir?

- Hazır YOLO ağırlıklarını fine-tune etme projesi değildir.
- Klasik OpenCV renk eşikleme, Hough çizgileri vb. ile CNN'i tamamen ikame eden şerit takip projesi değildir.
- Sensör mesafesinden ML ile engel kararı veren bir proje değildir.
- Bütün trafik işaretlerini, yayaları veya nesneleri tanıyan genel amaçlı bir araç değildir; yaya geçidi **işareti** algılanır, yaya tespiti ayrıca kapsamda değildir.
- GPS, haritalama/SLAM, gerçek karayolu otonom sürüşü, LiDAR tabanlı rota planlama veya hazır pist güzergâhını ezberleme projesi değildir.
- WASD/Wi-Fi arayüzü nihai otonom sistemin yerine geçmez; donanım, sürüş ve gerektiğinde veri toplama testleri içindir.
- Engel karşısında durmak kapsam dahilindedir; engelin çevresinden dolaşma algoritması kararlaştırılmamıştır.

## 2. Değiştirilmemesi gereken akademik kararlar

1. İki **ayrı CNN** geliştirilecektir: şerit takibi CNN'i ve trafik işareti algılama CNN'i.
2. Her iki ağın mimarisi proje kapsamında tasarlanacak, parametreler sıfırdan öğrenilecektir. Pretrained ağırlık, transfer learning, fine-tuning kullanılmayacaktır. PyTorch katmanları ve eğitim araçlarının kullanılması bu kararla çelişmez.
3. Veri setleri esas olarak ekip tarafından çekilecek ve etiketlenecektir. Araç kamerasının gerçek test ortamındaki görüşü temel alınacaktır.
4. Şerit CNN'i görüntüden **hedef noktanın (x, y) koordinatlarını** tahmin edecektir. Doğrudan WASD sınıflandırmasına veya yalnız direksiyon açısı tahminine sessizce dönüştürülmemelidir.
5. Tabela CNN'i yalnız STOP ve yaya geçidi sınıflarını tanıyacak, konumlarını bounding box ile belirleyecektir. Yalnız görüntü sınıflandırması yeterli değildir.
6. OpenCV; kamera okuma, kırpma, yeniden boyutlandırma, görüntü dönüşümleri ve debug görselleştirme gibi yardımcı işlerde kullanılabilir; şerit kararının ana üreticisi CNN'dir.
7. Mesafe güvenliği ESP32 üzerinde kural tabanlı olacaktır. Mesafe sensörü için ayrı öğrenme modeli veya ML veri seti oluşturulmayacaktır.
8. Eğitim, doğrulama ve test verileri ayrılacak, uygun veri artırma uygulanacak; model performansı ve fiziksel araç davranışı ölçülecektir.

## 3. Güncel sistem mimarisi

```text
A4Tech PK-925H USB kamera
           │ görüntü
           ▼
NVIDIA Jetson Orin Nano Super / Ubuntu / Python
           ├── Şerit CNN → hedef nokta (x,y) → yön/hız isteği
           ├── Tabela CNN → sınıf + bounding box → dur/yavaşla isteği
           └── Sürüş karar katmanı → seri komut
                        │ USB seri haberleşme
                        ▼
                    ESP32-S3 ◄── VL53L0X ToF mesafe sensörü (I²C)
                        │        Yerel güvenlik / motor durdurma
                        │ PWM ve yön pinleri
                        ▼
                 L298N motor sürücü sistemi
                        │
                        ▼
                     DC motorlar

Geliştirme/test sırasında alternatif komut kaynağı:
Telefon veya Windows PC ── yerel Wi-Fi ──► ESP32-S3
```

Şema nihai hedef mimarisini gösterir; CNN'lerin ve bütünleşik sürüşün hazır olduğu anlamına gelmez. Manuel Wi-Fi ve Jetson seri kontrolü aynı anda etkinleştirilecekse komut sahipliği ve öncelik ayrıca çözülmelidir.

### Jetson'ın görevleri

- Kameradan kare almak ve ön işleme yapmak.
- İki CNN için çıkarım çalıştırmak.
- Şerit hedefi ve tabela sonuçlarını sürüş isteğine çevirmek.
- ESP32'ye uygun komut göndermek, gerektiğinde telemetriyi okumak.
- Fiziksel engel güvenliğini ESP32 yerine üstlenmemek.

### ESP32-S3'ün görevleri

- Motor sürücüsünün PWM ve yön sinyallerini üretmek.
- Mesafe sensörünü doğrudan okumak ve geçerli ölçümleri değerlendirmek.
- Engel nedeniyle gerekli olduğunda Jetson veya manuel sürüş talebinden bağımsız olarak motoru durdurmak.
- Manuel test modunda telefon/PC komutlarını alabilmek.
- [PLAN] Komut kesintisi, sensör hatası ve kontrol kaynağı kaybında güvenli duruş mekanizması. Mevcut firmware'de hangi güvenliklerin gerçekten uygulandığı doğrulanmalıdır.

## 4. Donanım envanteri ve değişiklik geçmişi

| Parça | Güncel bilgi | Durum / not |
|---|---|---|
| NVIDIA Jetson Orin Nano Super | Ubuntu; kamera/ML/seri iletişim | İşletim sistemi ve temel kamera/seri testleri yapıldı. Araç üstü nihai montaj teyitsiz. |
| ESP32-S3 | ESP32-S3 N16R8 (16 MB Flash, 8 MB PSRAM) | Motor kontrolü, VL53L0X okuma, 115200 baud USB seri ve Wi-Fi manuel sürüş. L298N ile fiziksel mesafe artırılınca kilitlenme/reset sorunları ortadan kalktı. |
| L298N | Çift H-köprü DC motor sürücü (`XL4016` 7,5 V motor / `MP1584` 5 V lojik) | Pinler doğrulandı (`ENA=15, IN1=4, IN2=5, ENB=16, IN3=6, IN4=7`). `ENA/ENB/5V-EN` jumper'ları çıkarılmış. Polarite/kanal yönü `.ino` ile teyit edilmeli. |
| VL53L0X | I²C ToF mesafe sensörü (`GPIO 17 SDA, GPIO 18 SCL, 0x29 @ 100 kHz, 3V3`) | `Adafruit VL53L0X 1.2.5`, `LONG_RANGE` modu (`XSHUT/GPIO1` boş). Güvenlik: `>30 cm` PWM 100, `20–30 cm` PWM 65, `<=20 cm`/geçersiz/`>400 ms` eski veride duruş. |
| HC-SR04 | İlk proje önerisindeki ultrasonik sensör | Güncel denemelerde VL53L0X kullanılıyor. İlk formdaki donanım ile güncel uygulama arasındaki fark raporda açıklanmalı. |
| A4Tech PK-925H | USB webcam | 1280×720 / 30 FPS kamera ayarı görülmüş. |
| MP1584 | DC-DC buck dönüştürücü | ESP32-S3 5 V girişini beslemek için deneniyor; yükte gerilim düşümü bildirildi. |
| DC motorlar ve RC şasi | Sağ/sol motor gruplarıyla yön kontrolü | ESP32 ile motor sürme denendi; nihai manevra oranları henüz ayarlanacak. |
| Demo araç | Şerit görüntüsü toplama platformu | Virajları tek manevrada alamıyor; elle yönlendirme planlandı. Nihai RC araçla kamera geometrisi eşleşmeli. |
| Taşınabilir karton pist | Sağ ve sol şerit sınırları | 27 Kasım'da güncellendi; birleşim yerlerinde bazı kartonlar yukarıda kalabiliyor. |
| Batarya | 3S 5200 mAh LiPo (11,1 V nominal) + `XL4016` (7,5 V motor) + `MP1584` (5 V) | Jetson için ayrı güç dönüştürücü konfigürasyonu doğrulanacak. Tüm devrelerde ortak GND zorunlu. |

**Önemli değişiklik:** 26 Ekim bağlamında HC-SR04 bulunmasına rağmen Kasım sonundaki uygulama `VL53L0X.h` kullanan ESP32-S3 kodu ve ToF ölçüm kayıtlarına geçmiş durumda. Bu, sensörün güncel uygulamadaki değişimidir; mesafe kararının ESP32'de kural tabanlı kalması değişmemiştir. Ders öneri formunda donanım revizyonu onaylandı mı bilinmiyor.

### 4.1 Motor bağlantısı ve yön mantığı (30 Kasım güncellemesi)

Kullanıcı tarafından paylaşılan kesin GPIO haritası:
- **ESP32-S3 N16R8 – L298N:** `ENA=GPIO 15`, `IN1=GPIO 4`, `IN2=GPIO 5` (`OUT1/OUT2`: sağ ön+arka paralel); `ENB=GPIO 16`, `IN3=GPIO 6`, `IN4=GPIO 7` (`OUT3/OUT4`: sol ön+arka paralel). `ENA`, `ENB`, `5V-EN` jumper'ları çıkarılmıştır; 4 TT DC redüktörlü motorla diferansiyel (skid-steer) sürüş yapılır.
- **ESP32-S3 – VL53L0X:** `SDA=GPIO 17`, `SCL=GPIO 18`, `VIN=3V3`, `GND=GND` (`0x29`, `100 kHz`, Pololu `VL53L0X.h` — `calisankod.ino` içinde doğrulandı, `LONG_RANGE`, `XSHUT/GPIO1` bağlantısız).
- **Motor polaritesi ve kanal eşlemesi (`calisankod.ino` doğrulaması):** `ENA/IN1/IN2` (`LOW/HIGH` = ileri) fiziksel **SOL** grubu, `ENB/IN3/IN4` (`HIGH/LOW` = ileri) fiziksel **SAĞ** grubudur (`A` komutu `solMotor(hiz), sagMotor(0)` çalıştırır). `test.jetson.ino` bu eşlemeyi koruyarak `M,<sol>,<sag>` ve yumuşak `A/D` + `500 ms` watchdog ekler.
- **Seri hız ve PWM:** USB seri hızı **115200 baud**; PWM aralığı `0–255` (normal `100`, yavaş `65`).
- **Engel güvenlik kuralları (`test.jetson.ino` 30 Kasım güncellemesi):** Ölçüm aralığı `100 ms`, maksimum veri yaşı `400 ms`. `>35 cm`: tam/istenen PWM; `23–35 cm`: yavaşlatma; `<=23 cm`, I²C timeout veya `<20 mm` hatasında güvenlik duruşu. Pololu `VL53L0X` önü tamamen açıkken `>2000 mm` (ör. `8190 mm`) döndürdüğü için `>2000 mm` değerleri "yol açık (`250 cm`)" olarak kabul edilir (geçersiz ölçüm sayılmaz).
- **Not:** Eski bağlamda kalan `.ino` kaynak kodundaki kesin `HIGH/LOW` yön polaritesi ve tam seri mesaj formatı hâlâ `.ino` dosyası görülerek doğrulanmalıdır.

[KESİN] L298N yer değişikliği nedeniyle araç yönleri tam tersine dönmüştür; yeni kontrol yazılımında bu dikkate alınmalıdır. Ancak tersliğin fiziksel sağ/sol grup değişimi mi, polarite değişimi mi veya başka bir eşleme mi olduğu kaynak kodu ve tekerlek testiyle netleştirilmelidir. Önce tek tek motor gruplarını test et, sonra W/S/A/D eşlemesini doğrula. Arayüzde W her zaman fiziksel ileri, S geri, A sol, D sağ anlamına gelmelidir.

[TEST] Önceki motor testlerinde kullanıcı bir aşamada sorun olmadığını bildirdi. Bu bildirim, daha sonra yapılan yön ve besleme değişiklikleri sonrası sistemin tamamının sorunsuz olduğunu kanıtlamaz.

### 4.2 Manevra oranları

[KESİN] Kullanıcı viraj sırasında bir tarafın %0, diğer tarafın %100 olduğu çok sert dönüşleri istemiyor. Tek bir viraj davranışıyla, örneğin iç motor grubu %20 / dış grup %100 veya %20 / %80 oranlarıyla manevra kabiliyeti test edilecek. Bu iki oran örnektir; nihai oran seçilmedi. Sürüşün fiziksel olarak pist virajlarını alabilmesi önceliklidir.

[ÖNERİ] Manuel test arayüzünde hız ve iç/dış grup oranlarını ayarlanabilir yapmak; önce düz, sonra sol ve sağ virajı ayrı test etmek. PWM yüzdesi gerçek tekerlek hızı değildir; motor ölü bölgesi, yük ve zemin sürtünmesi nedeniyle %20 PWM'de tekerlek hareket etmeyebilir. Nihai modelden motor komutuna dönüşüm ayrı kontrol tasarımı gerektirir.

### 4.3 Güç ve yerleşim

[KESİN] ESP32'yi USB'den çıkarıp MP1584'ün 5 V çıkışı üzerinden kartın 5 V girişine bağlama planı var. Kullanıcı şu gözlemleri bildirdi:

- MP1584 yüksüzken 5,0 V gösteriyor.
- ESP32 bağlıyken yaklaşık 4,7 V görülüyor.
- USB ile beslenirken Wi-Fi ağ adı görünüyor.
- Buck beslemesiyle Wi-Fi ağ adı görünmüyor.

[GÜNCEL SORUN] Güç altında Wi-Fi başlatma problemi çözülmüş olarak kabul edilemez. 4,7 V ölçümü tek başına brownout teşhisi değildir. Kartın 5 V giriş yapısı, 3,3 V hattı, ani akım talebi, buck giriş/çıkışı, kablo kayıpları, GND ve reset logları kontrol edilmelidir. Kart üzerindeki iki USB portundan hangisinin USB-UART ve hangisinin native USB olduğu kart üzerindeki etiket veya model dokümanından doğrulanmalıdır; model bilinmeden fiziksel port tarifi verme.

[ÖNERİ] Güç teşhisini motor ve diğer yüksek akım yükleri ayrıyken yap. Kartın regülatör giriş sınırlarını doğrulamadan voltajı yükseltme. USB ve harici 5 V aynı anda bağlanacaksa kartın güç yolunu/backfeed korumasını doğrula. L298N'nin 5 V regülatör jumper'ı ve harici besleme ilişkisini kontrol et. Jetson beslemesini kendi kart gereksinimlerine uygun, doğrulanmış bir çözümle tasarla. LiPo/18650 paketlerinde uygun koruma, sigorta, güvenli şarj ve akım kapasitesi dikkate alınmalı. Araç montaj ve sürüşü için kablo takılması, ağırlık merkezi ve sabitleme kontrol edilmeli.

Eski bağlamda hedef çalışma süresi yaklaşık 5–10 dakikadır; batarya konfigürasyonu kesin değildir.

## 5. Mesafe sensörü ve ESP32 güvenlik katmanı

[KESİN] Mesafe okuma ve engel nedeniyle durdurma ESP32'de gerçekleşecek. Jetson'ın görüntü modeli veya manuel kullanıcının ileri komutu bu güvenlik kararını geçersiz kılamamalı.

### 5.1 Son gözlenen sensör çıktıları

28 Kasım gecesi erişilebilir son test konuşmasında örnek olarak şu seri loglar bulunuyor:

```text
Mesafe: 52.2 cm | PWM: 0 | Komut: X
GECERSIZ OLCUM | Kod: 4 | API: 0
GECERSIZ OLCUM | Kod: 4 | API: 0
GECERSIZ OLCUM | Kod: 4 | API: 0
Mesafe: 40.5 cm | PWM: 0 | Komut: X
Mesafe: 47.0 cm | PWM: 0 | Komut: X
Mesafe: 53.7 cm | PWM: 0 | Komut: X
Mesafe: 56.5 cm | PWM: 0 | Komut: X
Mesafe: 55.0 cm | PWM: 0 | Komut: X
Mesafe: 51.7 cm | PWM: 0 | Komut: X
Mesafe: 53.0 cm | PWM: 0 | Komut: X
```

Kullanıcı bu deneme için “olmadı yine” dedi. Ölçümler zaman zaman geçerli, zaman zaman geçersiz. PWM 0 ve X dur komutu gözleniyor; log tek başına hata nedeniyle mi yoksa manuel dur komutuyla mı durulduğunu kanıtlamaz. `Kod: 4` ve `API: 0` anlamı kullanılan kütüphane/sürüm ve logu yazan firmware görülmeden kesinleştirilmemelidir. Sabit bir cisimde ölçüm yapıldığı veya verilen değerlerin gerçek mesafe hatası olduğu varsayılmamalıdır.

### 5.2 Açık güvenlik kararları ve teşhis planı

- [AÇIK] I²C SDA/SCL pinleri, sensör breakout kartı, besleme gerilimi, pull-up bağlantısı, kütüphane sürümü, timing budget ve ölçüm modu.
- [AÇIK] Engel durma eşiği, yeniden hareket eşiği/histerezis, geçerli ölçüm filtresi, geçersiz ölçüm toleransı, bağlantı timeout değeri, geri sürüş davranışı.
- [ÖNERİ] Önce motorları devre dışı bırakarak sensörün tek başına farklı gerçek mesafe ve yüzeylerde logunu al. Sonra motor açık/kapalı ve USB/buck beslemesi karşılaştır. Ham mesafe, geçerlilik, zaman damgası, motor komutu ve durdurma nedeni ayrı alanlarda kaydedilsin.
- [ÖNERİ] Geçersiz ölçümleri sıfır mesafe veya sonsuz mesafe olarak körlemesine yorumlama; uzun süren veri yokluğu ve bağlantı kaybında güvenli duruş tasarla. Son geçerli ölçümün yaşını kontrol et. Kesin eşikleri fiziksel testten sonra belirle.

## 6. Manuel kontrol ve haberleşme

### 6.1 ESP32 yerel Wi-Fi kontrolü

28 Kasım'daki istekler iki ilişkili geliştirme senaryosudur:

- Telefon üzerinden yerel Wi-Fi ile ESP32'nin kontrol edilebildiği modern, sade web arayüzü.
- Bilgisayarda W/A/S/D ile araç manevra kabiliyeti testi; Arduino IDE'den yüklenecek ESP32-S3 firmware'i ve bilgisayar tarafı arayüzü. Kullanıcı bu aşamada aracı **ESP ile** süreceğini, Jetson kısmına henüz geçilmeyeceğini açıkça belirtti.

[KESİN] ESP32 ile doğrudan kontrol; yön tersliği düzeltilecek; aşırı sert dönüş yerine iki motor grubuna farklı PWM verilecek. Telefon arayüzü yerel ağ üzerinden olmalı; internet/cloud bağımlılığı amaçlanmıyor. Son kaynak kodu olmadığı için AP/STA seçimi, IP, SSID, parola, HTTP/WebSocket protokolü ve PC arayüzünün web mi masaüstü mü olduğu kesinleştirilemez. USB beslemede Wi-Fi adı görülmesi bir Wi-Fi yayınının başlatıldığını gösterir; sürüş arayüzünün bütün fonksiyonlarının test edildiği anlamına gelmez.

[ÖNERİ] Tek ESP32 firmware'i içinde ortak motor ve güvenlik fonksiyonları, manuel test için ayrı komut giriş katmanı. Web arayüzünde dokunmatik ileri/geri/sol/sağ/dur, bilgisayarda keydown/keyup, anlık durum ve hız bilgisi; tuş bırakma, pencere odağı kaybı, bağlantı kaybı halinde duruş. Sürekli komutun yenilenmediği durumda motor sürmemeli. Erişim yalnız yerel ve yetkili test ağı ile sınırlandırılmalı. Bu özelliklerin zaten yazıldığı varsayılmamalı.

### 6.2 Jetson–ESP32 USB seri testleri

[TEST] 10 Kasım'da Jetson üzerinden aşağıdaki komut çalıştırıldı:

```bash
python3 jetson_kontrol.py /dev/ttyACM0
```

İlk denemede port açma hatası görüldü:

```text
Seri port hatasi: [Errno 13] could not open port /dev/ttyACM0: [Errno 13] Permission denied: '/dev/ttyACM0'
```

Daha sonra aşağıdaki çıktı elde edildi; seri port açıldı ve ESP32'den veri okundu:

```text
Jetson USB portu: /dev/ttyACM0
ESP32: HATA KOMUT
ESP32: DURUM MESAFE=19.9cm PWM=0 YON=X KILIT=0

W: ileri | S: geri | A: sol | D: sag | X: dur | P: durum | Q: cikis
Her yon komutu Enter'dan sonra yalnizca 1 saniye calisir.
ILK MOTOR TESTINDE TEKERLEKLER HAVADA OLMALI.
```

Bu çıktı haberleşmenin en azından ESP32 telemetrisi açısından çalıştığını gösterir. Bütün yön komutlarının fiziksel araçta doğrulandığına dair yeterli kayıt yoktur; `HATA KOMUT` satırı ayrıca incelenmelidir. İlk izin hatasının tam olarak hangi işlemle çözüldüğü görünmüyor.

| Tuş | Önceki test aracındaki işlev |
|---|---|
| W | İleri |
| S | Geri |
| A | Sol |
| D | Sağ |
| X | Dur |
| P | Durum isteği |
| Q | Python test arayüzünden çıkış; ESP32 protokolünün parçası olduğu doğrulanmadı |

Bir saniyelik sürüş, önceki CLI test aracının davranışıdır; otonom kontrol döngüsünün nihai süresi değildir. Baud rate, mesaj sonlandırıcıları, ACK formatı ve yeni firmware ile uyumluluk henüz doğrulanmadı. Port adı yeniden bağlamada değişebilir. [ÖNERİ] Seri port sorunu tekrar ederse `ls -l /dev/ttyACM*`, `id`, `ls /dev/serial/by-id/` ile incele; cihazın grup izinlerine göre `dialout` üyeliği gerekebilir. Eski protokolü kontrol etmeden yeni mesaj formatı icat etme.

## 7. Jetson geliştirme ortamı ve kamera

### 7.1 Ortam bilgileri

- Jetson kullanıcı/hostname olarak sohbetlerde `apeacefulduck@apeacefulduck26` görülüyor. Ev dizini `/home/apeacefulduck`.
- Windows geliştirme dizini `C:\Users\Tahaa\otonom-arac` olarak kullanıldı. `.venv` üzerinden Python çalıştırıldı.
- Jetson'ın HDMI bağlantısı ile yerel masaüstü kullanıldı; laptop üzerinden monitörsüz/uzaktan kullanım da gündeme geldi. SSH/VS Code Remote SSH ve uzak masaüstü üzerinden dosya aktarımı konuşuldu. Kesin uzak masaüstü yazılımı, IP ve son çalışan konfigürasyon görünmüyor.
- Jetson'a Type-C bağlama veya uzaktan bağlantı ile güç kesme birbirinin yerine geçmez; SSH/uzak masaüstü oturumunu kapatmak cihazı kapatmaz.

### 7.2 Daha önce kullanılan Jetson komutları

```bash
# Geçerli güç modunu görüntüleme
sudo nvpmodel -q

# Cihazdaki mod listesini görme
 grep 'POWER_MODEL' /etc/nvpmodel.conf

# Daha önce kullanılan seri test
python3 jetson_kontrol.py /dev/ttyACM0

# Sistemi güvenli kapatma (standart Ubuntu komutu)
sudo shutdown -h now

# Kaynak/sıcaklık izleme (standart Jetson aracı)
tegrastats
```

26 Ekim'de `nvpmodel -q` çıktısı `25W`, ID 1 idi. Cihazdaki mod listesi:

| ID | Mod |
|---:|---|
| 0 | 15W |
| 1 | 25W |
| 2 | MAXN_SUPER |

`sudo nvpmodel -m 0` denemesi yeniden başlatma istedi. Sonrasında yeniden başlatma yapıldı mı, şu anda hangi mod aktif, bilinmiyor. Gerekirse `sudo nvpmodel -q` ile tekrar kontrol et. Güç modu değişikliğini batarya ve termal durum doğrulanmadan otomatik yapma.

### 7.3 Kamera

[TEST] A4Tech PK-925H kamera ile Jetson/OpenCV testinde 1280.0 × 720.0 çözünürlük ve 30.0 FPS ayarı okunmuş. Bu, ölçülmüş efektif FPS veya uçtan uca CNN hızını göstermez. Kullanıcı yaklaşık 25 cm mesafedeki bir görseli paylaşmış; 40 cm'den itibaren yazının güzel okunabildiğini bildirmiş. Kameranın yaklaşık 60 cm odak mesafesine sahip olup olmadığı önceki konuşmada soru olarak geçmiştir; üretici teknik verisi doğrulanmadı.

Önceki kamera testinde şu yaklaşım görüldü (tam güncel script değildir):

```python
import cv2
cap = cv2.VideoCapture(0, cv2.CAP_V4L2)
cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
cap.set(cv2.CAP_PROP_FPS, 30)
```

`/home/apeacefulduck/kamera_canli.py` dosyasında bir denemede Python kodunun içine shell heredoc satırı (`cat > ~/kamera_canli.py <<'PY'`) konulduğu için `SyntaxError` alınmıştır. Agent terminalde çalıştırılacak shell komutuyla `.py` dosyası içeriğini açık biçimde ayırmalıdır.

[AÇIK] 27 Kasım'da konuşulan görüntü toplama programının güncel yolu **29 Kasım'da doğrulandı:** `/home/apeacefulduck/otonom-arac/data_collection/collect_data.py` (`data/images/<session>/`, `data/raw_videos/`, `data/metadata/` çıktı klasörleriyle, varsayılan `--sample-fps 3`). Görüntülerin Windows'a aktarılması pilot set için tamamlandı (`data/lane/raw/`, 13 oturum, 458 kare).

[ÖNERİ] SSH çalışıyorsa Windows PowerShell'den `scp -r <kullanici>@<jetson-ip>:<gercek-veri-klasoru> <yerel-hedef>` kullanılabilir. Bu örnek şablondur; gerçek IP ve klasör bilinmiyor. Ham kayıtları silmeden dosya sayısı/örnekleri doğrula.

## 8. Pist ve şerit veri seti — güncel çalışma

### 8.1 Pist geometrisi ve fiziksel veri toplama

[KESİN] Test pistinin taşınabilir karton parçalar üzerinde kurulması, sağ ve sol şerit sınırlarının kamera tarafından görülebilmesi amaçlanıyor. Karton ve şerit renkleri için yüksek kontrast konuşuldu; nihai renk kombinasyonu erişilebilir metinlerde kesin olarak belirtilmemiştir. 27 Kasım'da güncellenen pistin fotoğrafları paylaşılmış; bazı karton birleşim yerlerinin yukarıda kalabildiği belirtilmiştir. Görseller bu derlemede yeniden incelenemediğinden pistin boyutları, şerit genişliği ve viraj yarıçapı çıkarılmamalıdır.

[KESİN] Son çalışma planı:

1. Demo araca yerleştirilen kamerayla düz yolları kaydetmek.
2. Şeridin ortasında, sağa yatık/sapmış ve sola yatık/sapmış araç konumlarını kaydetmek.
3. Demo araç virajları tek manevrada alamadığı için virajlarda aracı elle yönlendirmek/döndürmek ve görüntü toplamak.
4. Görüntüleri Jetson'dan Windows'a almak ve etiketleme/eğitim çalışmalarına geçmek.

Bu planın uygulanmaya başlandığı görülüyor; veri setinin tamamlandığı veya görüntülerin geometrik olarak yeterli bulunduğu doğrulanmadı. Kamera açısının şerit geometrisini yakalayabilmesi konusunda kullanıcı henüz emin değil; ilk test görüntüleriyle kontrol yapılmalı.

### 8.2 Elle döndürme ve kamera görüşünün tutarlılığı

[ÖNERİ] Elle yönlendirme, bu projede görüntü başına hedef nokta etiketi kullanıldığı için prensipte geçerlidir; aracı kimin döndürdüğü etiketin kendisi değildir. Ancak görüntü dağılımı gerçek sürüşü temsil etmelidir:

- Kamerayı mümkün olduğunca aynı yükseklik, pitch/yaw, montaj konumu ve çözünürlükte tut.
- Aracı kaldırarak kamera yüksekliğini veya görüş açısını değiştirme; virajda doğal, kademeli yön değişiklikleri oluştur. Kamerayı araçtan bağımsız elle çevirme.
- El, kol, ayak ve araç üzerindeki geçici nesneler görüntüyü kapatmasın. Hareket bulanıklığı ve geçiş kareleri incelensin.
- Her virajı giriş, orta ve çıkış aşamalarında; farklı yanal konum ve yön sapmalarıyla örnekle. Yalnızca şerit merkezinden kusursuz sürüş görüntüsü toplama; modelin hata düzeltme durumlarını öğrenmesi gerekir.
- Karton birleşim yerleri ve gölgeler gerçek pistte bulunacaksa veri setinde temsil edilmeli; ancak aracı fiziksel olarak takan veya kamera açısını anormal değiştiren çıkıntılar giderilmeli.
- Demo araç ile nihai RC aracın kamera görüşü farklıysa nihai araçtan ek veri topla ve test et. Kamera montajının değişmesi domain shift yaratabilir.

### 8.3 Veri formatı ve hedef nokta etiketi

[KESİN] Eğitim etiketi, tek bir görüntüde aracın izlemesi gereken hedef noktanın `(x, y)` koordinatlarıdır. Etiketin seçileceği bakış mesafesi/lookahead geometrisi, normalizasyon, görüntü kırpma alanı ve CSV dosya formatı henüz kararlaştırılmadı.

Örnek **önerilen** veri sözleşmesi (gerçek `etiketler.csv` içeriği değildir):

```csv
image_path,x,y,session_id
images/session_001/frame_000001.jpg,642,410,session_001
images/session_002/frame_000001.jpg,540,398,session_002
```

Buradaki değerler yalnız format örneğidir; gerçek etiket değildir. x ve y'nin orijinal piksel koordinatı mı yoksa normalize değer mi olduğu bir kez seçilerek dokümante edilmeli. Agent veri yükleyicide aynı koordinat dönüşümünü kullanmalı. Model çıkışı için 0–1 normalizasyonu önerilebilir; bunun kesin karar olduğu yazılmamalıdır.

[ÖNERİ] Etiketleme standardını önce küçük bir görüntü setinde doğrula. Şeridin ilerideki merkezini, sürüş açısından tutarlı bir bakış mesafesinde işaretle. Virajda hedef noktanın yalnız görünen yolun rastgele merkezine değil, takip edilecek yöne karşılık gelmesi gerekir. İki şerit sınırı görünmediğinde veya hedef belirsiz olduğunda ayrı inceleme/ret etiketi kullan. `y` koordinatını her görüntüde keyfî sabitleme; sabit lookahead satırı seçilecekse bunun iki koordinatlı hedef tanımı üzerindeki etkisini kullanıcıyla netleştir.

[ÖNERİ] Agent, görüntüleri sırayla açan, tıklanan noktayı gösteren, geri alma/düzeltme ve kaldığı yerden devam özellikli küçük bir etiketleme aracı geliştirebilir. Bu araç görüntülerin etiketlenmesini kolaylaştırır; insanın doğru hedefi seçme sorumluluğunu ortadan kaldırmaz. CVAT gibi araçlar da değerlendirilebilir. OpenCV ile yardımcı otomatik hedef önerileri üretilirse insan doğrulaması yapılmalı ve nihai otonom şerit tahmini hâlâ CNN'e ait olmalıdır.

### 8.4 Neden görüntü, etiket ve model kodu farklı şeylerdir?

Kullanıcı daha önce görüntüden koda nasıl geçildiğini ve `etiketler.csv` dosyasını kimin oluşturacağını sordu. Agent açıklarken şu ayrımı korumalı:

```text
Ham görüntü dosyası (piksel verileri)
      +
İnsan tarafından doğrulanmış hedef nokta / bounding box (etiket)
      ↓ Dataset + DataLoader + ön işleme
PyTorch tensörleri (girdi ve hedef)
      ↓ CNN ileri geçişi
Tahmin
      ↓ Tahmin ile gerçek etiketin loss üzerinden karşılaştırılması
Backpropagation + optimizer
      ↓
Öğrenilmiş model ağırlıkları
      ↓ Jetson üzerinde yeni görüntüye inference
Hedef nokta veya tabela tahmini → sürüş karar kodu
```

Görüntü program koduna çevrilmez; sayısal tensöre dönüştürülür. Etiketler doğru çıktıyı temsil eder. Etiketleme aracı CSV/JSON/XML üretebilir; kullanıcının her satırı elle yazması şart değildir. Agent kodu oluşturabilir ancak görmediği görüntüleri etiketlediğini veya etiketlerin doğruluğunu kanıtladığını söylememeli.

## 9. Trafik işareti veri seti

[KESİN] Yalnızca iki hedef sınıf vardır:

- STOP / DUR
- Yaya geçidi işareti

Her işaretin sınıfı ve bounding box'ı etiketlenecektir. İşaret olmayan görüntüler (negatif/background) da dahil edilecektir. Yalnız tabela kırpılmış fotoğrafla sınıflandırıcı eğitip konum tahminini atlamak mevcut görevi karşılamaz.

[PLAN] Tabelaları fiziksel pistte farklı konumlara koymak ve kameranın farklı mesafe, açı, aydınlatma, ölçek ve arka plan koşullarındaki görüntülerini kaydetmek. İşaretlerin yeri önceden sabitlenmiş bir tetik noktası olmayacak. Form esas olarak araç üzerindeki kamerayla görüntü toplama yöntemini öngörüyor; telefon/elde kamera ile ilk deneme yapılabilir ancak nihai veri ve test koşullarının yerine geçmez.

[ÖNERİ] CVAT, bounding box etiketleme için daha önce konuşulmuş aday araçlardan biridir; kesin seçim ve mevcut CVAT projesi doğrulanmadı. Tek tip etiket sözleşmesi belirle: örneğin `class_id`, `xmin`, `ymin`, `xmax`, `ymax`, görüntü boyutu ve `session_id`; ya da COCO benzeri biçim. Aynı karede birden fazla işaret bulunabilme durumunu veri ve ağ tasarımında değerlendir. Tek kutulu ağ seçilecekse tek nesne varsayımının sınırını açıkça belirt. Negatif karede sahte bounding box üretme; modelin nesne yok durumunu temsil edecek objectness/background mantığı tasarla.

[AÇIK] Tabela boyutları, adetleri, basılı/görsel tasarımları, sınıf ID sırası, çekim mesafeleri, görüntü miktarı ve veri setinin mevcut olup olmadığı doğrulanmadı. STOP'un kaç saniye duracağı, yaya geçidi için hız oranı ve durma/yavaşlama kararlarının tetikleme mesafeleri de henüz seçilmedi.

## 10. Veri yönetimi ve deney metodolojisi

[KESİN] İki veri seti birbirinden ayrı yönetilecek; train/validation/test ayrımı, uygun augmentation ve deneysel değerlendirme yapılacak. Aynı videonun veya kayıt oturumunun çok benzer ardışık karelerini rastgele bölerek test başarısını yapay olarak yükseltme.

[ÖNERİ] Oturum bazlı ayırma (grouped split): ham veri kaydında `session_id`, kamera kurulum sürümü, pist bölümü, gün/ışık bilgisi, düz/sol/sağ ve araç konumu gibi metadata sakla. Aynı oturumdan gelen korelasyonlu kareler aynı bölmede kalsın. Yeterli çeşitlilik sağlandığında farklı çekim oturumlarından bağımsız bir test seti ayrılabilir. Örneğin %70/%15/%15 başlangıç oranıdır; kesin oran değildir. Küçük veri setinde grouped K-fold cross-validation eğitim/validasyon kısmında uygulanabilir, nihai test seti ayrı tutulmalıdır. Hiperparametreleri test seti üzerinden ayarlama.

[ÖNERİ] Augmentation yalnız eğitim split'inde uygulanmalı. Renk/parlaklık, hafif blur ve gerçek koşullara uygun geometrik dönüşümler denenebilir. Geometrik dönüşümlerde hedef koordinatı ve bounding box'lar da dönüşmeli; şerit görüntüsünde yatay flip yapılırsa `x` değeri uygun şekilde yansıtılmalı. Tabela görüntüsünde yazıyı ters çeviren veya anlamsızlaştıran dönüşümleri körlemesine kullanma. Veri artırma gerçek çekim çeşitliliğinin yerine geçmez.

[ÖNERİ] Ham veriyi değiştirme; etiketleri, split manifestlerini, rastgele tohumları, eğitim konfigürasyonunu, kullanılan paket sürümlerini, checkpoint'leri, ölçümleri ve başarısız deneyleri ayrı kaydet. Sınıf dağılımını, viraj türlerini, araç ofsetlerini, negatif görüntüleri ve oturum sayısını raporla.

### Önerilen dosya organizasyonu (mevcut repository yapısı değildir)

```text
otonom-arac/
  README.md
  docs/
    AGENT_OTONOM_RC_ARAC_PROJE_BAGLAMI.md
  firmware/
    esp32_s3/                  # güncel .ino, pin haritası, kontrol/sensör kodu
  tools/
    capture/                   # kamera kayıt scriptleri
    labeling/                  # hedef nokta / bbox etiketleme araçları
    manual_control/            # PC/telefon test arayüzleri
  data/
    lane/raw/                  # değiştirilmeyen ham veri
    lane/annotations/
    lane/splits/
    signs/raw/
    signs/annotations/
    signs/splits/
  ml/
    lane/                      # model, dataset, train, evaluate
    signs/
  runtime/
    jetson/                    # inference, karar, seri iletişim
  configs/
  checkpoints/
  experiments/
  tests/
```

Mevcut dosyaları otomatik olarak bu yapıya taşımadan önce repository'yi incele. Ham veri ve büyük checkpoint'leri normal Git'e körlemesine ekleme.

## 11. Makine öğrenmesi geliştirme durumu

### 11.1 Windows üzerinde ilk PyTorch eğitimi

[TEST] 10 Kasım'da Windows üzerinde aşağıdaki komut başarıyla çalıştırıldı:

```powershell
cd C:\Users\Tahaa\otonom-arac
.\.venv\Scripts\python.exe ilk_egitim.py
```

Alınan gerçek çıktı:

```text
Kullanılan cihaz: cuda
Epoch 0: Loss = 18.267609
Epoch 100: Loss = 0.001186
Epoch 200: Loss = 0.000000
Epoch 300: Loss = 0.000000
Öğrenilen ağırlık: 1.9999985694885254
Öğrenilen bias: 0.9999997615814209
```

Bu, Windows ortamında CUDA ile basit bir eğitim denemesinin çalıştığını ve yaklaşık `y = 2x + 1` ilişkisine yakın parametreler öğrenildiğini gösteriyor. Loss'un ekranda 0.000000 yazması tam matematiksel sıfır olduğunu kanıtlamaz; yazdırma hassasiyeti ile ilgilidir. Bu deney **şerit veya tabela CNN'inin eğitildiği anlamına gelmez**. Kullanıcı eğitim çıktılarını anlamak ve sonraki aşamaya öğrenerek geçmek istiyor.

[PLAN] Eğitim ve ağır geliştirme işlerini CUDA destekli Windows bilgisayarda yürütmek, öğrenilmiş modelleri Jetson'a aktarıp inference çalıştırmak mantıklı akıştır. İlk CUDA denemesi Windows'ta yapılmıştır; nihai eğitim konumu ve deployment biçimi henüz kesin olarak seçilmemiştir. Python/PyTorch/CUDA/JetPack sürümlerini koddan/ortamdan kontrol et; uyumluluğu varsayma.

### 11.2 Şerit takibi CNN'i

[KESİN] Görev, görüntüden iki koordinatlı hedef nokta regresyonudur. Ağ sıfırdan tasarlanacak ve rastgele başlatılmış ağırlıklarla eğitilecektir.

[ÖNERİ] Baseline yaklaşım: küçük bir CNN omurgası (Conv2d → aktivasyon → downsampling blokları), uygun özellik birleştirme katmanı ve iki değer üreten regression head. Girdi boyutu, kanal sayısı, katman adetleri, optimizer, learning rate, batch size ve epoch sayısını küçük deneylerle seç. Normalizasyon ve hedef koordinat temsili kesinleşmeden son katman aktivasyonu seçme. MSE veya Smooth L1 gibi koordinat regresyon loss'ları karşılaştırılabilir. Parametre sayısı, validation loss ve gerçek inference latency birlikte değerlendirilmeli.

[ÖNERİ] Metrikler: x/y ayrı MAE, iki boyutlu Öklid piksel hatası, RMSE, hata yüzdelikleri ve hata dağılımı. Model normalize koordinat üretiyorsa fiziksel/orijinal piksel karşılığını doğru dönüştür. Düz/sol viraj/sağ viraj ve farklı yanal sapma durumlarını ayrı raporla. Görüntü üstünde gerçek hedef ile tahmin noktasını çizerek niteliksel hata analizi yap.

[AÇIK] Kesin model mimarisi, model giriş boyutu, loss, normalize koordinat sistemi, eğitim konfigürasyonu, en iyi checkpoint ve başarı eşiği yoktur. Gerçek veri seti üzerinden tamamlanmış bir eğitim çıktısı mevcut bağlamda görülmüyor.

### 11.3 Trafik işareti CNN'i

[KESİN] Sıfırdan eğitilen bir CNN ile iki işaretin sınıfı ve bounding box konumu bulunacaktır; işaret yok durumu temsil edilmelidir.

[ÖNERİ] Küçük özel CNN omurgası ve uygun detection head tasarımı. Nesne varlığı/arka plan, sınıf ve kutu regresyonu ayrı çıktılar ve kayıplarla temsil edilebilir. Birden fazla nesne bekleniyorsa tek bbox çıktısı yerine grid/anchor-free veya başka çoklu tahmin tasarımı gerekir. Hangi yaklaşımın seçileceği, veri seti ve gerçek pist gereksinimleri doğrulandıktan sonra belirlenmeli. Hazır eğitilmiş bir detector'ın ağırlıklarını kullanma. Toplam loss bileşenleri ve katsayıları deneysel olarak seçilmeli; negatif örnekte kutu loss'u doğru maskelenmeli.

[ÖNERİ] Metrikler: sınıf bazlı precision, recall, F1, IoU, AP ve mAP; false positive/false negative örnekleri, özellikle STOP kaçırma ve tabela olmayan görüntülerde yanlış tetikleme. Confidence ve IoU eşikleri validation verisi üzerinden seçilmeli. Kullanılan IoU eşiği belirtilmeli (ör. mAP@0.5 gibi). Nesne sayısı ve sınıf dengesizliği raporlanmalı.

### 11.4 Akademik değerlendirme, cross-validation ve uncertainty

Daha önce ders içeriğinde cross-validation setup ve uncertainty konuları tartışıldı. Kullanıcının ders materyalleri bu derlemede doğrudan erişilebilir olmadığından öğretim elemanının beş maddesini aynen aktarmak veya kesin zorunluluklarını tahmin etmek doğru değildir. Aşağıdakiler, mevcut proje hedefleriyle uyumlu **önerilen** deneylerdir:

| Başlık | Projede uygulanabilecek deney |
|---|---|
| Baseline | Küçük CNN ile başlangıç modeli; diğer mimari/hiperparametre denemelerine referans. İsteğe bağlı basit regresyon baseline'ı nihai CNN'in yerine geçmez. |
| Cross-validation | Oturum bazlı GroupKFold; fold ortalama ve standart sapmalarını raporlama; bağımsız test setini ayrı tutma. |
| Overfitting | Train/validation loss ve metrik eğrileri; farklı veri artırma/regularization deneyleri. |
| Uncertainty | Şerit regresyonu için farklı seed/fold modellerinin tahmin dağılımı veya uygun bir uncertainty yöntemi; tabela için confidence kalibrasyonu ve hata analizi. Confidence tek başına kesin olasılık değildir. |
| Ablation | Veri artırma açık/kapalı, farklı giriş çözünürlüğü veya CNN kapasitesi; aynı split ve ölçüm koşullarında karşılaştırma. |
| Generalization | Görülmemiş çekim oturumları, farklı aydınlatma ve tabela/engel konumlarıyla test. |
| Gerçek zamanlılık | Jetson üzerinde ölçülen kamera + preprocessing + iki inference + komut gecikmesi; efektif FPS ve kaynak kullanımı. |

Belirsizlik için raporlanan standart sapmanın modelin her karedeki epistemik/aleatorik belirsizliğiyle aynı kavram olmadığını açıklamak gerekir. Daha ayrıntılı uncertainty yöntemi seçilecekse kalibrasyon ve fiziksel güvenlik davranışı da tasarlanmalıdır.

## 12. Nihai sürüş kararı ve kontrol entegrasyonu

[KESİN] Şerit CNN'i hedef noktayı üretecek; Jetson bu tahmini motor yön/hız isteğine çevirecek. ESP32 motor kontrolünü ve yerel engel güvenliğini uygulayacak. Tabela davranışları şerit takibiyle entegre edilecek.

[ÖNERİ] Önce tahminleri görüntü üzerinde gözlemle, sonra motorlar havadayken komutları test et, ardından düşük hızda fiziksel piste geç. Hedef x koordinatı ile referans görüntü merkezi arasındaki fark başlangıçta yön hatası olarak kullanılabilir; y koordinatı, kamera geometrisi ve lookahead seçimi ile birlikte değerlendirilmelidir. Kontrolcü (ör. oransal/PID benzeri veya geometrik yöntem) ve hız eşlemesi henüz seçilmedi. Sabit oranlı manuel dönüş testini nihai otonom kontrol algoritmasıyla karıştırma.

Önerilen kavramsal öncelik sırası:

```text
Acil duruş / bağlantı veya sensör güvenlik hatası
    ↓ öncelikli
ESP32 fiziksel engel nedeniyle duruş
    ↓
Jetson STOP tabela duruş durumu
    ↓
Yaya geçidi hız sınırı
    ↓
Şerit takibi yön ve normal hız isteği
```

Bu sıra, mevcut engel güvenliği gereksiniminden türetilen bir tasarım önerisidir; uygulanmış state machine değildir. STOP tabelası görüşte kalırken sürekli yeniden duruşa girmeyi önleyen mantık, güvenli devam koşulu, kaç saniye duracağı, hız düşürme süresi, tabelayı hangi confidence/bbox koşulunda kabul edeceği, şerit kaybında ve gecikmiş inference'da ne yapacağı açık kararlardır. Hareketin yeniden başlaması her durumda yerel engel güvenliğiyle uyumlu olmalıdır.

[ÖNERİ] Jetson inference çıktısı eskiyse/şerit belirsizse motor talebinin güvenli davranışa dönmesini sağla. ESP32'de iletişim watchdog'u, güvenli boot, motor PWM sıfırlama ve kontrol kaynağı sahipliği tasarla. Manuel kontrol ile otonom kontrolün birbirine karşı motor komutu göndermesini önle. Test sırasında operatörün acil durdurma erişimi olmalı.

## 13. Fiziksel test ve kabul planı

Henüz sayısal başarı eşikleri belirlenmediği için aşağıdaki tablo **önerilen test matrisi** olup yapılmış test sonuçları değildir.

| Test | Ölçülecek / kaydedilecek |
|---|---|
| ESP32 motor yönleri | W/S/A/D/X komutu ve gerçek fiziksel yön; sağ/sol grup PWM değerleri. |
| Viraj manevrası | İç/dış grup oranları, virajı tek manevrada alabilme, şerit dışına çıkma. |
| Besleme | USB/buck altında 5 V ve gerekiyorsa 3,3 V, Wi-Fi başlatma, reset; motor yükünde davranış. |
| ToF sensör | Farklı mesafe/yüzey/ışık koşullarında geçerli ölçüm oranı, ölçüm hatası, geçersiz ölçüm serileri. |
| Engel duruşu | Komut, algılama ve durma zamanları; durma mesafesi; tekrar hareketin güvenli koşulu. |
| Manuel kontrol | Tuş bırakma, bağlantı kaybı, pencere/telefon odağı kaybı ve dur komutu. |
| USB seri | Port erişimi, komut/yanıt doğruluğu, hatalı mesaj, bağlantı kaybında güvenli davranış. |
| Kamera | Görüş alanı, netlik, farklı pist konumları, düşen kareler, efektif FPS. |
| Şerit CNN | Bağımsız test setinde koordinat hata metrikleri; overlay ve başarısız örnekler. |
| Tabela CNN | İki sınıfın bbox ve algılama metrikleri; negatif örnekler; görülmemiş konumlar. |
| Otonom pist | Tur tamamlama, şerit dışına çıkma, insan müdahalesi, STOP duruşu, yaya geçidi yavaşlaması, engel duruşu. |
| Jetson performansı | Güç modu, sıcaklık, efektif FPS, inference ve uçtan uca komut gecikmesi. |

İlk motor testlerinde tekerlekler havada olsun. Fiziksel sürüş testinde düşük hız, kontrollü alan ve acil duruş imkânı sağlanmalı. Sonuçlar başarılı/başarısız olarak gerekçeli ve ölçülebilir şekilde kaydedilmeli. Gerçek pist testlerini modelin offline test başarısıyla aynı şey olarak raporlama.

## 14. Proje takvimi

İlk bağlam dosyasındaki iş planı (planlanan haftalar, gerçek ilerleme durumu değil):

| İş paketi | Hafta |
|---|---|
| Literatür araştırması | H1–H2 |
| Donanım kurulumu ve sistem tasarımı | H1–H2 |
| Veri setinin temini ve işaretlenmesi | H2–H4 |
| Şerit takibi modelinin geliştirilmesi | H3–H6 |
| Trafik işareti algılama modelinin geliştirilmesi | H4–H7 |
| HC-SR04 ve ESP32 entegrasyonu (ilk formdaki adı) | H5–H7 |
| Sistem entegrasyonu ve testler | H6–H8 |
| Sunum ve rapor hazırlığı | H7–H8 |

| Hafta | Başlangıç |
|---|---|
| H1 | 26.10.2026 |
| H2 | 02.11.2026 |
| H3 | 09.11.2026 |
| H4 | 16.11.2026 |
| H5 | 23.11.2026 |
| H6 | 30.11.2026 |
| H7 | 07.12.2026 |
| H8 | 14.12.2026 |

Önceki konuşmalarda **21.12.2026 sunum hedefi**, **28.12.2026–08.01.2027 final dönemi** olarak belirlenmişti. Bu tarihler bu dosya için yeniden üniversite takviminden doğrulanmadı. 29 Kasım itibarıyla H5'in sonundayız; H6 başlayacak. Gerçek veri toplama ve iki CNN eğitiminin tamamlandığı doğrulanmadığından eski plan otomatik olarak tamamlanmış kabul edilemez.

## 15. 29 Kasım 2026 itibarıyla durum özeti

| Bileşen | Kanıta dayalı son durum |
|---|---|
| Jetson Ubuntu kurulumu | TEST: çalışıyor. |
| Windows Python/PyTorch CUDA | TEST: basit regresyon eğitimi çalıştı. |
| ESP32 motor kontrolü | TEST: önceki aşamada olumlu bildirim; güncel yön ve manevra retesti gerekli. |
| L298N yön eşlemesi | GÜNCEL SORUN: yer değişikliği sonrası ters yön bildirildi; düzeltmenin test sonucu yok. |
| Jetson–ESP32 seri bağlantı | TEST: port açıldı ve ESP32 telemetrisi okundu; başlangıçta izin ve HATA KOMUT çıktıları görüldü. |
| ESP32 yerel Wi-Fi | TEST: USB ile ağ adı görünüyordu; harici beslemede görünmüyor. |
| MP1584 harici besleme | GÜNCEL SORUN: 5,0 V yüksüz / 4,7 V yüklü bildirimi, Wi-Fi sorunu. |
| VL53L0X ToF | GÜNCEL SORUN: geçerli ve geçersiz ölçümler karışık; çözüm teyitsiz. |
| Karton pist | TEST: güncellendiği bildirildi; birleşim yerleri ve kamera açısı değerlendirilecek. |
| Kamera | TEST: 1280×720, 30 FPS ayarı okunmuş; 40 cm'den sonra yazı netliği olumlu bildirilmiş. |
| Şerit veri toplama | PLAN/UYGULAMA BAŞLANGICI: demo araçla düz yollar ve elle yönlendirilen virajlar; kayıt miktarı teyitsiz. |
| Jetson'dan Windows'a görüntü aktarımı | PLAN: konuşuldu; tamamlanma teyitsiz. |
| Şerit hedef nokta etiketleri | AÇIK: etiket sözleşmesi ve gerçek dataset durumu bilinmiyor. |
| Şerit CNN eğitimi | AÇIK: eğitilmiş model/checkpoint kanıtı yok. |
| Tabela veri seti ve CNN eğitimi | AÇIK: tamamlanmış veri veya model kanıtı yok. |
| Jetson nihai araç montajı ve güç | AÇIK: tamamlanmış kurulum doğrulanmadı. |
| Tam otonom sürüş | AÇIK: bütünleşik başarılı test kanıtı yok. |
| Rapor/sunum | PLAN: deney sonuçları ve donanım revizyonu açıklanarak hazırlanacak. |

## 16. Agent için öncelikli sonraki görevler

Aşağıdaki sıra, zaman kısıtı ve mevcut sorunlar dikkate alınarak bu dokümana eklenen **önerilen uygulama planıdır**. Son konuşmalardaki ESP32 manuel test odağı ile kamera veri toplama odağı paralel yürütülebilir. Jetson'la fiziksel motor kontrolü, kullanıcı bu aşamaya geçmeye karar verene kadar ertelenmelidir.

### P0 — Mevcut durumu devral ve koru

- [ ] Güncel `.ino` dosyası, PC/web arayüzü, kamera kayıt script'i, Jetson seri script'i ve varsa repository ağacını incele.
- [ ] Çalışan firmware'in bir kopyasını al; gerçek pin haritasını, motor yönlerini, sensör modelini, kütüphane sürümünü ve güç bağlantısını dokümante et.
- [ ] Güncel verilerin nerede olduğunu ve kaç çekim oturumu bulunduğunu belirle.

### P1 — ESP32 manuel sürüş ve güvenlik

- [ ] MP1584/ESP32 besleme ve Wi-Fi sorununu izole et, test sonuçlarını kaydet.
- [ ] VL53L0X geçersiz ölçüm sorununu motorlar devre dışıyken teşhis et; gerekirse besleme ve I²C kontrolü yap.
- [ ] Motor yönlerini L298N yer değişikliğine göre doğrula/düzelt.
- [ ] Telefon ve PC/WASD ile ESP32 üzerinden güvenli manuel sürüşü test et; kullanıcının istediği iç/dış PWM oranıyla viraj kabiliyetini ölç.
- [ ] Bağlantı kaybı, tuş bırakma ve engelde duruş davranışlarını doğrula.

### P1 — Paralel: Şerit görüntüleri ve ilk CNN

- [ ] Demo kamera görüntülerinde şerit geometrisi ve netliği kontrol et; nihai araç kamera montajıyla uyumu değerlendir.
- [ ] Düz, sağ/sol sapmış, viraj giriş/orta/çıkış ve farklı çekim koşulları verilerini kaydet.
- [ ] Jetson'dan Windows'a ham veriyi aktar; örnekleri kontrol et ve oturum kimliği ekle.
- [ ] Hedef nokta etiket standardını belirle; küçük pilot veri setinde etiketleme aracı ve dataset loader'ı doğrula.
- [ ] CNN baseline'ını sıfırdan yaz ve eğit; train/validation/test ayrımı ve gerçek görüntü üzerine tahmin çizimiyle değerlendir.

### P2 — Tabela CNN'i ve Jetson deployment

- [ ] STOP/yaya geçidi ve negatif kareleri topla; bounding box etiketlerini oluştur/doğrula.
- [ ] Sıfırdan detection CNN'i tasarla ve eğit; metrikleri hesapla.
- [ ] Modellerin Jetson üzerinde ön işleme ve inference uyumluluğunu test et; ilk aşamada motorlar devre dışı.
- [ ] İki CNN'in çıktısını karar katmanına bağla, önce simüle komut/seri log üzerinden doğrula.

### P3 — Nihai entegrasyon, pist testleri, akademik teslim

- [ ] Güç dağıtımı ve fiziksel Jetson/kamera montajını güvenli biçimde tamamla; nihai araçtan doğrulama verisi al.
- [ ] Jetson–ESP32 komut protokolü ve yerel güvenlik önceliğini doğrula.
- [ ] Düşük hızdan başlayarak tam pist ve tabela/engel senaryolarını test et.
- [ ] Deney sonuçlarını, hata analizi, eğitim eğrileri, gerçek zamanlı performans ve donanım değişiklikleriyle raporla.
- [ ] 21 Aralık sunum hedefi için çalışan demo, sunum ve tekrarlanabilir kaynak dosyalarını hazırla; eksik kalanları açıkça belirt.

## 17. Açık kararlar / bilgi eksikleri — kesinmiş gibi kullanılmamalı

| Konu | Gerekli bilgi veya karar |
|---|---|
| ESP32 donanımı | Kartın tam modeli, USB port etiketleri, SDA/SCL, tüm motor pinleri ve güncel firmware. |
| Motor sistemi | Sürücü ve motor sayısı, kanal-grup eşlemesi, motor polaritesi, nihai PWM oranı/hızı. |
| Güç | Batarya, MP1584 giriş gerilimi, yük akımı, ortak GND, Jetson besleme yöntemi ve montaj. |
| Sensör | VL53L0X hata kodlarının anlamı, geçerli ölçüm politikası, eşikler, yeniden sürüş koşulları. |
| Manuel kontrol | AP/STA, ağ bilgileri, protokol, PC arayüzü ve güvenli kontrol sahipliği. |
| Seri protokol | Baud rate, mesaj sonlandırıcı, hata/ACK, timeout ve eski/yeni firmware uyumluluğu. |
| Kamera | Nihai montaj yüksekliği/açısı, gerçek FPS, kayıt script'i, dosya yolu ve kaydedilen görüntü miktarı. |
| Pist | Nihai renk/şerit genişliği, viraj geometrisi ve çıkıntıların giderilmesi. |
| ML verisi | Etiket sözleşmeleri, oturum sayısı, split oranları, örnek sayısı, augmentation. |
| CNN'ler | Mimari, giriş boyutu, loss, optimizer, eğitim hiperparametreleri, checkpoint ve başarı eşikleri. |
| Kontrol | Hedef koordinat → PWM/yön dönüşümü, tabela durum makinesi ve şerit kaybında davranış. |
| Akademik içerik | Ders PDF'lerindeki kesin değerlendirme maddeleri, orijinal form, sensör revizyonunun resmî kabulü. |

Agent bu konularda ilk olarak mevcut dosyalardan ve test verilerinden bilgi çıkarmalı. Kullanıcıya daha önce verilmiş soruları tekrar sormamalı; yalnız karar gerçekten gerekiyorsa ve eldeki materyal yetmiyorsa odaklı şekilde netleştirmelidir.

## 18. Kaynaklar ve izlenebilirlik

### Erişilen proje kaynakları

- `otonom_rc_arac_proje_baglamı.md` — 26 Ekim 2026 tarihli önceki ana bağlam; akademik kararlar, ilk formun özeti, iş planı, başlangıç durumu.
- 22 Ekim: Otonom Araç İşlevleri, Proje İşlevleri, literatür/haftalık plan ve fine-tuning tartışmaları.
- 26 Ekim: Sonraki Aşamayı Planlama, Karton Renk Seçimi, Jetson Remote SSH Kurulumu.
- 25 Ekim–28 Kasım: Montaj Bağlantıları Planı ve dalları; ESP32-S3, L298N, Wi-Fi/MP1584, manuel kontrol ve VL53L0X logları.
- 10 Kasım: Kamera Görüntü İşleme Planı, Görüntü İşleme Planı, Jetson Görüntü Alma, seri bağlantı testi; kamera ve CUDA eğitim çıktıları.
- 27 Kasım: Şerit Takibi Planı; güncellenen pist, demo araç, elle viraj yönlendirme, veri kaydı ve aktarımı.
- 28 Kasım: VL53L0X geçersiz ölçüm kayıtları ve bilgisayardan WASD ile ESP32 üzerinden sürüş isteği.

Bu sohbetlerin yalnız erişilebilir mesaj/kesitleri kullanılmıştır. Geçmişte paylaşılan görseller, tüm asistan yanıtları, güncel firmware/repository ve ders belgelerinin orijinalleri bu dosya için yeniden incelenememiştir.

### İlk proje bağlamında aktarılan akademik kaynak bağlantıları

1. https://ieeexplore.ieee.org/document/8500547
2. https://ieeexplore.ieee.org/document/6706807

Bu bağlantıların içeriği bu derleme kapsamında yeniden araştırılmadı; başlıkları, yöntemleri ve proje ile ilişkileri doğrulanmadan literatür sonucu atfetme.

---

## 19. Agent'a doğrudan talimat (kısa başlangıç promptu)

> Bu dosyayı projenin ana bağlamı olarak kullan. Mevcut kod ve fiziksel bağlantılardan doğrulanabilir bilgileri çıkararak yalnızca istenen aşamada ilerle. Projeyi hazır ağırlıklı model veya fine-tuning ile değiştirme; şerit için iki koordinatlı hedef regresyonu, iki sınıflı tabela için sınıf + bounding box algılama ve ESP32 üzerinde bağımsız kural tabanlı engel güvenliğini koru. Güncel sensör VL53L0X, ilk formdaki sensör HC-SR04'tür; farkı saklama. ESP32 manuel sürüş, L298N yön tersliği, MP1584 besleme sorunu ve sensör geçersiz ölçümleri güncel donanım başlıklarıdır. Şerit veri toplama demo araçla başlamış olup elle viraj yönlendirme ve kamera geometrisi kontrolü gerekiyor. Kaynak kodu görmeden pin, seri protokol, dosya yolu, model eğitimi veya başarı sonucu uydurma. Önce mevcut çalışan sürümü koru, sonra değişiklikleri küçük adımlarla yap, test yöntemini ve ölçülen sonucu açıkla. Kullanıcı henüz Jetson ile fiziksel sürüş aşamasına geçilmesini istemiyorsa ESP32 manuel test sınırında kal. Eğitim ve akademik rapor için gerçek ölçümleri, split'leri, model konfigürasyonlarını ve başarısızlıkları kayıt altına al. Bir öneri ile kesinleşmiş kararı birbirine karıştırma. Yeni kararları bu belgeye tarih ve gerekçesiyle ekle.

---

## 20. 1 Aralık 2026 Güncellemesi — 3 Durumlu Etiketleme, Güvenli Başlatma ve Analiz Kayıt Paketi

- **[KESİN] ESP32 Protokolü Korunur:** `test.jetson.ino` değiştirilmez; Python tarafı mevcut `M,<sol>,<sag>` ve `X` seri komutlarını kullanır.
- **[KESİN] 3 Durumlu Şerit Etiketi (`ok` / `no_target` / `skip`):**
  - `ok`: Koordinat `(x, y)` + hedef geçerliliği (`1.0`) eğitimi.
  - `no_target`: Yalnız geçerlilik (`0.0`) eğitimi; koordinat loss'u uygulanmaz (`ml/lane/train.py`).
  - `skip`: Bozuk/kararsız kayıt; eğitim ve split dışında tutulur. Eski `skip` kareleri **kesinlikle** otomatik `no_target`'a dönüştürülmez (`ml/lane/split.py`).
- **[KESİN] Güvenli Sürüş Başlatma ve Hedef Kaybı Davranışı (`runtime/jetson/lane_autonomous.py`):**
  - Uygulama açılışında motorlar durmuş (`paused=True`) başlar; kamera ve model hazır olmadan `START` etkinleşmez.
  - `STOP` anında `X` gönderir; kamera ve kayıt çalışmaya devam edebilir.
  - 3 çıkışlı (`predict_validity=True`) modelde hedef kaybı eşiği aşılırsa kilitli duruş (`HEDEF_KAYBI`) uygulanır; otomatik geri gitmez, tekrar `START` bekler. 2 çıkışlı modelde geçerlilik özelliği varmış gibi gösterilmez.
- **[AÇIK] Doğrulanması Gereken Jetson Maddeleri:**
  - Jetson üzerinde gerçek encoder codec desteği (`mp4v` / `MJPG` / `XVID`), kayıt açık vs kapalı kontrol döngüsü FPS/gecikme karşılaştırması ve kameradan motora uçtan uca toplam gecikme (henüz ölçülmedi).
  - İlk 30–50 pilot etiket diğer sohbette incelenip onaylanmadan tüm pilot etiketleme veya eğitim başlatılmayacaktır.
- **[KESİN] Jetson Çalışma Dizini ve Sanal Ortam Yolları (1 Aralık 2026 Doğrulaması):**
  - Jetson GitHub deposu: `/home/apeacefulduck/ML-2026` (IP: `192.168.1.188`)
  - Jetson Python `.venv` yolu (PyTorch kurulu): `/home/apeacefulduck/otonom-arac/.venv/bin/activate` (alternatif: `/home/apeacefulduck/otonom-rc/.venv/bin/activate`)
  - Çalıştırma öncesi `cd ~/ML-2026 && source ~/otonom-arac/.venv/bin/activate && export PYTHONPATH=.` kullanılır.

---

## 21. 1 Aralık 2026 (Akşam) Güncellemesi — `track_v2` Pist Geometrisi Revizyonu

- **[KESİN] Fiziksel Pist Revizyonu (`track_v2`):**
  - Kullanıcı, önceki köşeli dönüşlerin yerine daha geniş ve yuvarlatılmış virajlara sahip yeni pist (`track_v2`) oluşturmuştur.
  - Eski (`track_v1` / pilot) ham veriler, etiketler, split'ler, checkpoint'ler ve deney çıktıları **silinmez ve üzerine yazılmaz**; yeni pist verileri eski verilerle otomatik birleştirilmez.
- **[KESİN] `track_v2` Dosya ve Çıktı Ayrımı:**
  - Ham görüntüler: `data/lane/track_v2/raw/<session_id>/`
  - Ham videolar: `data/lane/track_v2/raw_videos/<session_id>.avi`
  - Oturum metadata'sı: `data/lane/track_v2/metadata/<session_id>.csv` ve `<session_id>.json`
  - Etiketler: `data/lane/track_v2/annotations/etiketler.csv`
  - Oturum bazlı bölme: `data/lane/track_v2/splits/` (`train.csv`, `val.csv`, `test.csv`, `split_summary.json`)
  - Deneyler ve ağırlıklar: `experiments/lane_track_v2_<deney_adi>/` ve `checkpoints/lane_track_v2_<deney_adi>_best.pt`
- **[KESİN] Etiketleme Sözleşmesi (Başlangıç):**
  - Orijinal görüntü koordinatında üstten ~`%60` yüksekliğindeki takip edilen yol merkezi (`ok`), güvenilir hedef seçilemeyen kareler (`no_target`), eğitim dışı bırakılacak bozuk/tekrarlı kareler (`skip`).
  - İlk 30–50 temsili kare (düz, viraj giriş/iç/çıkış, hedef kaybı) incelenip onaylanmadan toplu etiketleme veya eğitim başlatılmayacaktır.
- **[TEST] Kontrol Güvenliği (`LaneControlTracker` — Sentetik Doğrulama):**
  - Geçersiz karenin koordinatı EMA/türev geçmişine alınmaz; ilk geçersiz karede anında `X` gönderilir; `invalid_streak` yalnızca çalışırken artar ve `loss_patience` eşiğini aşınca kilitli `HEDEF_KAYBI` durumuna geçer; `START` ile yeniden başlatmada EMA/türev geçmişi sıfırlanır. Sentetik testlerle doğrulandı; Jetson üzerinde fiziksel pist sürüşü henüz yapılmadı.

---

## 22. 4 Aralık 2026 Güncellemesi — Yeni Kamera Açısı (`kitkat` Pilot Veri Seti), CUDA Eğitimi ve PWM Güncellemesi

- **Ne değişti:**
  - Yeni kamera açısıyla toplanan `kitkat` oturumları (`C:\Users\Tahaa\OneDrive\Belgeler\ChatGPT\ml agent\JetsonDataset\`) proje altına aktarıldı (`data/lane/kitkat/`), eski veri setleri ve checkpoint'ler korundu.
  - Windows PC'de CUDA (`NVIDIA GeForce GTX 1650`) üzerinde sıfırdan yeni bir `LaneCNN` (`predict_validity=True`, `224x128`, `crop_top_frac=0.15`, `basic` augmentation, 80 epoch) eğitildi.
  - Kontrol varsayılanları kullanıcı isteğiyle güncellendi: `runtime/jetson/lane_autonomous.py` içinde `--base-pwm 75` ve `--turn-boost 65` (maksimum dönüş PWM'i `75 + 65 = 140`), `test.jetson.ino` içinde `NORMAL_HIZ = 75` yapıldı.
- **Veri oturumları ve sayıları (`data/lane/kitkat/splits/` — tümü `ok`, eksik dosya `0`):**
  - `train.csv` (441 kare): `20261203_205339_314598_c8ab4a17` (`kitkatduzyol`, 191) + `20261203_230059_936548_7cffcc41` (`kitkatviraj2`, 250).
  - `val.csv` (335 kare): `20261203_201305_026011_e5434603` (`kitkatviraj1`, 189) + `20261203_225101_704365_9d7895b2` (`kitkatduzyol2`, 146).
  - `test.csv` (66 kare — yalnızca test): `20261203_234124_986098_2a135a8d` (`kitkat_test1`, 66).
  - Not: `20261203_223825_084406_d0d66a43` (`kitkatviraj2`) 0 kare olduğu için boş oturum olarak dışarıda kaldı.
- **Model ve çıktı yolları:**
  - Yeni checkpoint: `checkpoints/lane_kitkat_224x128_best.pt` (en iyi epoch: 71, 175.535 parametre).
  - Deney çıktıları: `experiments/lane_kitkat_224x128/` (`metrics.json`, `history.json`, `loss_curve.png`, `test_predictions.json`, `test_overlays/`).
- **Test sonuçları (`kitkat_test1`, 1280×720 piksel uzayı):**
  - `x_mae_px`: `56.33 px`, `y_mae_px`: `6.16 px`, `euclid_mean_px`: `57.67 px`, `euclid_median_px`: `43.5 px`, `euclid_p90_px`: `115.1 px`, `euclid_rmse_px`: `78.77 px`.
  - Veri setinde `no_target` karesi bulunmadığından `validity_tpr = 1.0` (negatif sınıf yok); `HEDEF_KAYBI` eşiği gerçek `no_target` kareleriyle ayrıca test edilmedi.
- **Henüz doğrulanmayanlar ve sıradaki adım:**
  - Yeni checkpoint (`checkpoints/lane_kitkat_224x128_best.pt`) henüz Jetson'a kopyalanmadı; Jetson üzerindeki `rc-web.service` / `web_rc/lane_autonomous_web.py` servis yapılandırması ve canlı doğrulama henüz yapılmadı.
  - `test.jetson.ino` (`NORMAL_HIZ = 75`) henüz ESP32-S3'e yüklenmedi (kullanıcı bildirimi).
  - Sıradaki adım: Checkpoint'i Jetson'a kopyalamak, `systemctl cat rc-web.service` ile aktif `--ckpt` ve PWM parametrelerini doğrulamak, araç hareketsizken kamera/tahmin kontrolü yapıp ardından gözetimli düşük hız pist testi gerçekleştirmek.

---

## 23. 5 Aralık 2026 Güncellemesi — Tabela CNN'i (`SignCNN`) Mimari, Etiketleme ve Aşama Kararları

- **[KESİN] Aşamalı Veri Toplama Planı:**
  - Şerit takibi sonrası trafik işareti koluna (`P2`) geçilmiştir.
  - İlk aşamada yalnızca **`STOP` (`stop`)** tabelası ve işaret olmayan **negatif (boş pist)** görüntüleri toplanacaktır.
  - **`Yaya geçidi` (`crosswalk`)** verisi ve eğitimi bir sonraki aşamada eklenecektir (nihai sistemde her iki sınıf da bulunacaktır).
- **[KESİN] Etiketleme Aracı ve Formatı:**
  - Bounding box etiketlemesi için **CVAT** kullanılacaktır.
  - Export formatı **COCO 1.0** (`instances_default.json`) olarak alınacak; negatif kareler CVAT'a yüklenip kutu çizilmeden kaydedilecektir.
  - Veri bölme (`train/val/test`) işlemi, şerit veri setinde olduğu gibi çekim oturumu bazlı (`session_id` / grouped split) yapılacaktır.
- **[KESİN] `SignCNN` Mimari Tercihi ve Kod Sadeleştirme Kuralı:**
  - Aynı karede birden fazla tabela (ör. `STOP` ve `Yaya geçidi`) bulunabilmesi için **sıfırdan PyTorch ile yazılmış anchor-free, tek ölçekli grid tabanlı çoklu-nesne CNN** mimarisi seçilmiştir (pretrained ağırlık / fine-tuning yok).
  - Sunumda öğretim üyesinin kodu sildirip elle yeniden yazdırma ihtimali nedeniyle `ml/signs/` altındaki model, loss ve NMS kodları şişirilmeden kısa, sade, okunabilir ve kolay anlatılabilir tutulacaktır.
  - Kod yapısı yalnızca `stop` ile başlasa bile sonradan `crosswalk` eklendiğinde mimariyi baştan yazmayı gerektirmeyecek şekilde sınıf sayısına (`num_classes`) göre parametrik tasarlanacaktır.
- **[AÇIK] Sürüş Karar Katmanı Parametreleri:**
  - Confidence eşiği, ardışık kare doğrulaması, tetikleme bounding box boyutu/alanı, `STOP` durma süresi, tekrar durmayı önleyen cooldown süresi ve `Yaya geçidi` hız düşürme oranı kodda CLI/config parametresi olarak bırakılacak; kesin eşikler gerçek pist ve kamera testleriyle belirlenecektir.


---

## 24. 9 Aralık 2026 Güncellemesi — `SignCNN` (STOP v1) Eğitimi, Testi ve Jetson Çift-Model CUDA Gözlem Entegrasyonu

- **[TEST] Veri Seti Doğrulaması (`STOP_v1`):** `manifest.csv` ile `549/549` SHA256, `1280×720` boyut, kutu sınırları ve oturum ayrımı (`train ∩ val = train ∩ test = val ∩ test = ∅`) **0 hata** ile doğrulandı (`train: 268 STOP + 126 neg`, `val: 30 + 30`, `test: 50 + 45`).
- **[KESİN] Sıfırdan `SignCNN` (`ml/signs/`):** Tek ölçekli anchor-free (`stride=8`, `384×216 → 48×27`), `526.350` parametre, `num_classes` parametrik (`crosswalk` için hazır), üstten kırpma yok, yatay aynalama yok. Binary Focal Loss (`alpha=0.25, gamma=2.0`) + GIoU/SmoothL1 kutu kaybı + saf PyTorch NMS (`iou=0.45`).
- **[TEST] Windows GTX 1650 CUDA Eğitimi ve Bağımsız Test:**
  - Checkpoint: `checkpoints/sign_stop_v1_384x216_best.pt` (`SHA256: d32505dc016c7d2bc66b18cfd9619721ed20d79905c92e1bd658374b4046e85c`), en iyi epoch `56`, validation PR eşiği `0.8371` (`val_AP50=1.0000`, `val_AP50:95=0.8773`).
  - Bağımsız test (`50` STOP + `45` negatif): `AP50=1.0000`, `AP75=1.0000`, `AP50:95=0.8426`, `TP=50 / FP=0 / FN=0`, `P=R=F1=1.0000`, `50/50` pozitif tespit, `0/45` negatif yanlış alarm, kısmi (`23/23`) ve tam (`27/27`) levhalarda %100 tespit. (Not: Aynı pist ve 4 oturum nedeniyle genelleme sınırı raporda belirtildi.)
- **[KESİN / TEST] Jetson Çift-Model CUDA Gözlem Entegrasyonu (`192.168.1.188`):**
  - Aktif şerit modeli `checkpoints/lane_kitkatv3_224x128_best.pt` korundu; `lane_autonomous_web.py` hem `LaneCNN` hem `SignCNN` (`StopSignObserver`) için varsayılan **PyTorch FP32 `cuda:0`** (`eval()` + `inference_mode()`, sessiz CPU fallback yok) olarak güncellendi.
  - STOP çıktısı yalnızca görsel gözlem amaçlıdır; sahte seri port müdahalesizlik testi (`ml/signs/test_non_interference.py`) ve mevcut 14 web/dataset testi geçti.
  - Jetson Orin Nano `cuda:0` FP32 ölçümü (200 kare): şerit tek başına `113.31 FPS` (`2.67/2.95 ms` GPU), iki model asenkron gözlemle `95.86 FPS` kontrol döngüsü (`10.20/12.39 ms` döngü p50/p95, `26.6 MiB` GPU alloc).
  - Yedek: `~/backups/rc_web_pre_stop_20261209/`. Servis yeniden başlatma (`sudo systemctl restart rc-web.service`) ve fiziksel pist doğrulaması kullanıcı onayına bırakıldı. Detaylı rapor: `experiments/sign_stop_v1/STOP_DENEY_RAPORU.md`.

- **[KESİN / TEST] Kullanıcı İsteğiyle STOP Tabelasında Anında Durma Eklendi (9 Aralık 2026, 04:05):**
  - `ml/signs/stop_action.py` (`StopActionController`) yazıldı ve Jetson `lane_autonomous_web.py`, `web_control.py` ve `live_page.html` içine entegre edildi.
  - Varsayılan davranış: taze (`stale=False`) bir STOP tespiti (`score >= eşik`, `confirm_frames=1`) geldiği anda `X` gönderilir, araç kilitli duruşa (`STOP_TABELASI`, `paused=True`) geçer ve tekrar `START` bekler; `START` sonrası `4.0 sn` cooldown ile aracın tabelayı geçmesine izin verilir.
  - Web arayüzünden **STOP'ta Durma: AÇIK / KAPALI** (gözlem moduna dönüş) ve **Durma şekli** (`Tam Dur (START bekle)` / `3 sn Dur + Devam` / `5 sn Dur + Devam`) canlı seçilebilir.
  - Doğrulama: `ml/signs/test_stop_action.py` (5 senaryo) + Jetson `test_web_control` & `test_stop_dataset` (`14/14 OK`).
