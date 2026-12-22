#!/usr/bin/env bash
# Boot a built semaje-stt image and prove it works end to end (used by CI).
#
#   scripts/smoke_image.sh IMAGE [--expect-omnilingual] [-- extra docker run args]
#
# Runs the container with STT_API_TOKEN set (the healthcheck must still pass),
# checks it runs as a non-root user, waits for Docker's own HEALTHCHECK to report
# healthy, runs scripts/smoke_check.py (fixture on both engines, response shape,
# auth, metrics, optional synthesized-speech check), then stops it and checks the
# graceful-shutdown log line. Models download at runtime; nothing is committed.
set -euo pipefail
cd "$(dirname "$0")/.."

IMAGE="${1:?usage: smoke_image.sh IMAGE [--expect-omnilingual] [-- docker run args]}"
shift
EXPECT=()
if [ "${1:-}" = "--expect-omnilingual" ]; then EXPECT=(--expect-omnilingual); shift; fi
if [ "${1:-}" = "--" ]; then shift; fi

NAME="stt-smoke-$$"
PORT="${SMOKE_PORT:-18011}"
TOKEN="smoke-$(date +%s)-$$"
READY_TIMEOUT="${SMOKE_READY_TIMEOUT:-1200}"

cleanup() {
  status=$?
  if [ $status -ne 0 ]; then
    echo "---- container logs (last 80 lines) ----"
    docker logs "$NAME" 2>&1 | tail -80 || true
  fi
  docker rm -f "$NAME" >/dev/null 2>&1 || true
  exit $status
}
trap cleanup EXIT

docker run -d --name "$NAME" -p "127.0.0.1:${PORT}:8011" \
  -e STT_API_TOKEN="$TOKEN" -e STT_LOG_LEVEL=INFO "$@" "$IMAGE" >/dev/null

uid="$(docker exec "$NAME" id -u)"
[ "$uid" != "0" ] || { echo "SMOKE FAIL: container runs as root"; exit 1; }
echo "ok  non-root user (uid $uid)"

SPEECH=()
if command -v espeak-ng >/dev/null 2>&1; then
  espeak-ng -v en-us -s 140 -w /tmp/stt-smoke-speech.wav "The quick brown fox jumps over the lazy dog."
  SPEECH=(--speech /tmp/stt-smoke-speech.wav)
fi

python3 scripts/smoke_check.py --url "http://127.0.0.1:${PORT}" --token "$TOKEN" \
  --fixture tests/fixtures/tone-1s.wav --ready-timeout "$READY_TIMEOUT" ${EXPECT[@]+"${EXPECT[@]}"} ${SPEECH[@]+"${SPEECH[@]}"}

# Docker's own HEALTHCHECK (no token) must agree once the service is ready.
for _ in $(seq 1 40); do
  health="$(docker inspect -f '{{.State.Health.Status}}' "$NAME")"
  [ "$health" = "healthy" ] && break
  sleep 3
done
[ "$health" = "healthy" ] || { echo "SMOKE FAIL: Docker HEALTHCHECK is '$health' with STT_API_TOKEN set"; exit 1; }
echo "ok  docker healthcheck healthy with a token set"

docker stop -t 40 "$NAME" >/dev/null
docker logs "$NAME" 2>&1 | grep -q '"msg": "stt.stop"' || { echo "SMOKE FAIL: no graceful shutdown (stt.stop) log"; exit 1; }
docker logs "$NAME" 2>&1 | grep -q "$TOKEN" && { echo "SMOKE FAIL: API token appears in logs"; exit 1; }
echo "ok  graceful shutdown, token not logged"
echo "IMAGE SMOKE PASS: $IMAGE"
