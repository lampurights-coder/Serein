#!/bin/sh
set -eu
D=/home/talie/arshia/Serein
exec systemd-run --user --unit=serein-monitor --collect --working-directory="$D" "$D/tools/dist/usr/bin/prometheus" --config.file="$D/monitoring/prometheus.yml" --storage.tsdb.path="$D/data/metrics" --storage.tsdb.retention.time=7d --storage.tsdb.retention.size=256MB --web.listen-address=127.0.0.1:9090