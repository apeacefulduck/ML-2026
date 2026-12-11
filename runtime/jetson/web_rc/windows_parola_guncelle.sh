#!/usr/bin/env bash
set -euo pipefail
if [ "$(id -u)" -ne 0 ]; then echo 'sudo ile çalıştırın.' >&2; exit 1; fi
printf '%s' 'Windows jetsontransfer hesabının parolası (PIN değil): '
IFS= read -r -s rc_password
printf '\n'
if [ -z "$rc_password" ]; then echo 'Boş parola kabul edilmedi.' >&2; exit 1; fi
umask 077
file=$(mktemp /etc/samba/rc-jetsondataset.XXXXXX)
trap 'rm -f "$file"' EXIT
printf 'username=jetsontransfer\npassword=%s\n' "$rc_password" > "$file"
unset rc_password
chmod 600 "$file"
mv -f "$file" /etc/samba/rc-jetsondataset.credentials
trap - EXIT
systemctl reset-failed 'mnt-rc\x2dveriseti.mount' || true
if runuser -u apeacefulduck -- timeout 25 ls /mnt/rc-veriseti >/dev/null; then
  echo 'Windows paylaşımına erişildi.'
else
  echo 'Paylaşım hâlâ açılamadı; Windows hesap ve paylaşım izinlerini kontrol edin.' >&2
  exit 1
fi
