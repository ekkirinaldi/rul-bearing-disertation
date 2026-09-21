#!/usr/bin/env bash
# Remove the RUL demo from the server, leaving nothing of it behind.
#
# It takes down only what the deployment created: the rul-demo compose project
# (container, image, volumes), the rul-demo nginx site and its symlink, and
# /srv/apps/rul-demo. It does not touch the certbot certificate for
# demovector.shop, any other container, or any shared nginx configuration.
#
# Run on the server as root:  /srv/apps/rul-demo/uninstall.sh
set -euo pipefail

APP_DIR="/srv/apps/rul-demo"
SITE="rul-demo"

echo "==> stopping the rul-demo compose project"
if [ -f "${APP_DIR}/docker-compose.yml" ]; then
  docker compose -p rul-demo -f "${APP_DIR}/docker-compose.yml" down --rmi local -v || true
else
  docker rm -f rul-demo 2>/dev/null || true
fi

echo "==> removing the nginx site"
rm -f "/etc/nginx/sites-enabled/${SITE}" "/etc/nginx/sites-available/${SITE}"

echo "==> checking nginx configuration before reloading"
if nginx -t; then
  systemctl reload nginx
  echo "    nginx reloaded"
else
  echo "    nginx -t FAILED — not reloading; fix the configuration first" >&2
  exit 1
fi

echo "==> removing ${APP_DIR}"
rm -rf "${APP_DIR}"

cat <<'DONE'

Removed: the container and its image, the nginx site, and /srv/apps/rul-demo.
Left alone: the certbot certificate for demovector.shop, every other container,
and all shared nginx configuration. demovector.shop now has no site, so nginx
answers it with the default server.
DONE
