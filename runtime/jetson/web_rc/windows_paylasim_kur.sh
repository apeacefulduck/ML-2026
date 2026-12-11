#!/usr/bin/env bash
set -euo pipefail
if [ "$(id -u)" -ne 0 ]; then
  printf '%s\n' 'Bu betiği sudo ile çalıştırın.' >&2
  exit 1
fi
cred=/etc/samba/rc-jetsondataset.credentials
printf '%s' 'Windows kullanıcısı jetsontransfer için Windows parolası: '
IFS= read -r -s rc_password
printf '\n'
if [ -z "$rc_password" ]; then
  printf '%s\n' 'Boş parola ile kurulum yapılmadı.' >&2
  exit 1
fi
if ! command -v mount.cifs >/dev/null; then
  apt-get update
  DEBIAN_FRONTEND=noninteractive apt-get install -y cifs-utils
fi
install -d -m 755 /etc/samba /mnt/rc-veriseti
umask 077
temp_cred=$(mktemp /etc/samba/rc-jetsondataset.XXXXXX)
trap 'rm -f "$temp_cred"' EXIT
printf 'username=%s\npassword=%s\n' 'jetsontransfer' "$rc_password" > "$temp_cred"
unset rc_password
chmod 600 "$temp_cred"
mv -f "$temp_cred" "$cred"
trap - EXIT
cat > /etc/systemd/system/mnt-rc\\x2dveriseti.mount <<'EOF'
[Unit]
Description=Windows JetsonDataset paylasimi
After=network-online.target
Wants=network-online.target

[Mount]
What=//apeacefulduck.local/JetsonDataset
Where=/mnt/rc-veriseti
Type=cifs
Options=credentials=/etc/samba/rc-jetsondataset.credentials,uid=apeacefulduck,gid=apeacefulduck,vers=3.0,soft,echo_interval=10,_netdev
TimeoutSec=20
EOF
cat > /etc/systemd/system/mnt-rc\\x2dveriseti.automount <<'EOF'
[Unit]
Description=Windows JetsonDataset otomatik baglantisi

[Automount]
Where=/mnt/rc-veriseti
TimeoutIdleSec=120

[Install]
WantedBy=multi-user.target
EOF
install -m 644 '/home/apeacefulduck/Documents/ChatGPT/ml agent/web_rc/rc-transfer.service' /etc/systemd/system/rc-transfer.service
systemctl daemon-reload
systemctl enable 'mnt-rc\x2dveriseti.automount' rc-transfer.service
systemctl stop 'mnt-rc\x2dveriseti.automount' || true
systemctl reset-failed 'mnt-rc\x2dveriseti.mount' || true
systemctl start 'mnt-rc\x2dveriseti.automount'
systemctl restart rc-transfer.service
if runuser -u apeacefulduck -- timeout 25 ls /mnt/rc-veriseti >/dev/null; then
  printf '%s\n' 'Paylaşıma erişildi. Otomatik aktarım servisi etkin.'
  if mountpoint -q /mnt/jetson-test; then
    umount /mnt/jetson-test
    printf '%s\n' 'Geçici /mnt/jetson-test bağlantısı kaldırıldı.'
  fi
else
  printf '%s\n' 'Paylaşım henüz açılamadı. Windows paylaşım iznini ve parolayı kontrol edin.' >&2
  exit 1
fi
