#!/bin/sh
set -eu
cat > /app/config.py <<'PY'
def read_port(settings):
    port = settings.get("port")
    return 8080 if port is None else port
PY
sed -i 's/if port:/if port is not None:/' /app/launch.py
