# Geçici RC web kontrolü

Bu paket `~/ML-2026` dosyalarını veya modellerini değiştirmez. Masaüstü notundaki `lane_track_v2_relabel_224x128_best.pt`, `track_v2`, `/dev/ttyACM0`, 115200 baud ve PWM 65 kullanılır. Kayıtlar mevcut proje `logs/` dizinine yazılır.

**Servisi etkinleştirmeden önce:** ESP32'ye gerçekten `test.jetson.ino` veya güvenilir komut zaman aşımı olan uyumlu bir firmware yüklendiğini, motor gücü kesikken ve tekerlekler havadayken doğrulayın. `calisankod.ino` içinde komut bağlantısı zaman aşımı bulunamadı. Web sunucusunun `X` yazması motorların fiziksel olarak durduğunu kanıtlamaz. Çalışırken Jetson–ESP32 bağlantısını kesip motor çıkışlarının durduğunu gözleyin. Bu testte araç sabitlenmeli ve bağımsız güç kesme erişimi bulunmalıdır.

`test.jetson.ino` kaynağında 500 ms zaman aşımı var; sensör okuması ve döngüdeki bloklamalar nedeniyle fiziksel durma süresi tam 500 ms garantisi değildir. ESP32 programını bu paket yüklemez. Açılışta donanım ve güç elektroniğinin güvenli durumunu da ayrıca doğrulayın.

Ağ: NetworkManager profillerinde otomatik bağlanma açıktı. Windows ve Jetson aynı yerel ağda olmalı. Yerel IP değişebilir; router üzerinde DHCP rezervasyonu tercih edin. Güvenilir özel ağda kullanın; HTTP şifrelemesizdir ve internet üzerinden erişime açılmamalıdır.

Servisi kurmak için cihaz ve firmware doğrulandıktan sonra Jetson'da:

```bash
sudo install -m 644 '/home/apeacefulduck/Documents/ChatGPT/ml agent/web_rc/rc-web.service' /etc/systemd/system/rc-web.service
sudo systemctl daemon-reload
sudo systemctl enable --now rc-web.service
sudo systemctl status rc-web.service
```

Kamera veya seri port yoksa servis hata verir ve tekrar dener. Başka uygulama aynı seri port veya kamerayı kullanmamalı. Servis açılışta sürüşü başlatmaz; model ve kamera hazır olunca arayüz çalışır. İzin/aygıt adı farklıysa servis dosyasındaki port ve kullanıcıyı kontrol edin. Kayıtlı Wi-Fi açılışta bağlanmazsa `nmcli connection show` ile profili ve NetworkManager ayarlarını kontrol edin.

Jetson'da adres ve kişisel erişim anahtarını görmek için:

```bash
hostname -I
cat '/home/apeacefulduck/Documents/ChatGPT/ml agent/web_rc/rc-web.env'
```

Windows tarayıcısında `http://JETSON_IP:8080/#ANAHTAR` açın; `ANAHTAR`, `RC_WEB_TOKEN=` sonrasındaki değerdir. Adres Jetson yeniden bağlandığında değişebilir. Anahtarı paylaşmayın. Durdur `X\n` gönderir; tarayıcıdan 2 saniye heartbeat alınmazsa da `X\n` denenir. Ağ veya seri port arızasında duruş ESP32 watchdog'una bağlıdır. Başka bir yetkili sekme heartbeat göndermeye devam ederse bu tarayıcı zaman aşımı çalışmaz.

Servisi kapatmak: `sudo systemctl disable --now rc-web.service`. Kayıtları incelemek: `journalctl -u rc-web.service -b`.
