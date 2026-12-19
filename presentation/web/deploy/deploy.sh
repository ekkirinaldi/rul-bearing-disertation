#!/usr/bin/env bash
# Publish the web deck to toto.vektor.international.
#
#   bash presentation/web/deploy/deploy.sh user@host
#
# Rebuilds the site, copies it to /srv/apps/toto-sidang/site, installs the
# nginx site on first run and asks certbot for a certificate. The remote user
# needs sudo. DNS for toto.vektor.international must point at the host.
set -euo pipefail
HOST="${1:?usage: deploy.sh user@host}"
HERE="$(cd "$(dirname "$0")" && pwd)"
APP=/srv/apps/toto-sidang
DOMAIN=toto.vektor.international

python3 "$HERE/../build_site.py"
ssh "$HOST" "sudo mkdir -p $APP/site && sudo chown -R \$(id -un) $APP"
rsync -az --delete "$HERE/../site/" "$HOST:$APP/site/"
scp "$HERE/nginx-toto-sidang.conf" "$HOST:$APP/nginx.conf"
ssh "$HOST" bash -s <<REMOTE
set -euo pipefail
# This host's nginx.conf includes conf.d/*.conf only (no sites-enabled).
if [ ! -e /etc/nginx/conf.d/toto-sidang.conf ]; then
  sudo cp $APP/nginx.conf /etc/nginx/conf.d/toto-sidang.conf
  sudo nginx -t && sudo systemctl reload nginx
fi
# Certificate only once DNS points here; certbot fails otherwise.
if [ "\$(dig +short $DOMAIN | tail -1)" = "\$(curl -s -4 ifconfig.me)" ] && [ ! -d /etc/letsencrypt/live/$DOMAIN ]; then
  sudo certbot --nginx -d $DOMAIN --redirect --non-interactive --agree-tos --keep-until-expiring
fi
sudo chmod -R a+rX $APP/site
sudo nginx -t && sudo systemctl reload nginx
REMOTE
curl -sI -H "Host: $DOMAIN" "http://${HOST#*@}/" | head -1
