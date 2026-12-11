# Web üzerinden veri toplama

Kurulu rc-web servisi, güncellenen kodu kullanmak için yeniden başlatılmalıdır: `sudo systemctl restart rc-web.service`. Her açılışta otonom mod durdurulmuş başlar. Otonom ekranda canlı kamera ve modelin hesapladığı yön/komut görülür.

Veri toplama modunda bir oturum adı girip Kaydı başlat'a basın. Araç elle hareket ettirilebilir; Windows klavyesinde W/A/S/D basılı tutularak motorlar da sürülebilir. Tuş bırakılınca, pencere odağını kaybedince veya komut yenilemesi kesilince `X` gönderilir. Durdur veya Kaydı bitir de `X` gönderir. Fiziksel acil durdurmayı ve ESP32 watchdog'unu sınayın. Mod değiştirilince motor durdurulur ve açık kayıt tamamlanır.

Kayıt, `~/ML-2026/data/web_datasets/OTURUM/` altında ham JPEG, ham AVI ve metadata içerir. Kayıt bitince ZIP oluşturulur; bu işlem tamamlanmadan aktarılacak dosya görünmez. Orijinal görüntüler saklanır. Video varsayılan 30 FPS ile kodlanır; kuyruk dolarsa kareler düşebilir ve bu oturum bilgisinde sayılır. Video süresi gerçek zamanla birebir olmayabilir.

Windows'a otomatik aktarım için paylaşım, CIFS bağlama ve `rc-transfer.service` kurulumu gereklidir; bunlar henüz tamamlanmamıştır. Jetson'da `cifs-utils` kurulu görünmüyor. Aktarım servisi sadece `/mnt/rc-veriseti` gerçekten bağlıyken tamamlanan ZIP dosyalarını paylaşımın köküne kopyalar, SHA-256 ile doğrular, Jetson dosyalarını silmez ve paylaşım erişimi yoksa daha sonra yeniden dener. Windows paylaşım adresi ve kullanıcı adı gerekir. Parolayı sohbet üzerinden göndermeyin.
