#!/bin/sh
set -eu

if [ -n "${NETEM_DELAY:-}" ]; then
  tc qdisc replace dev eth0 root netem \
    delay "$NETEM_DELAY" "${NETEM_JITTER:-0ms}" \
    loss "${NETEM_LOSS:-0%}" \
    rate "${NETEM_RATE:-1000mbit}"
fi

exec "$@"
