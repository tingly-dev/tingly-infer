#!/usr/bin/env bash
# Smoke-test the CPU container image: start it read-only, wait for /readyz and
# run one chat completion against the baked-in SmolLM2 135M model.
#
#   script/smoke-image.sh
#
# Environment: IMAGE (tingly-infer:cpu), PORT (18191), NAME (random).
set -Eeuo pipefail

IMAGE=${IMAGE:-tingly-infer:cpu}
PORT=${PORT:-18191}
NAME=${NAME:-tingly-infer-smoke-$$}
BASE="http://127.0.0.1:$PORT"
# The container is local; never route loopback through http_proxy.
curl() { command curl --noproxy '*' "$@"; }

cleanup() { docker rm -f "$NAME" >/dev/null 2>&1 || true; }
trap cleanup EXIT

docker run -d --name "$NAME" --read-only --tmpfs /tmp -p "127.0.0.1:$PORT:18191" "$IMAGE" >/dev/null

for _ in $(seq 1 90); do
	if curl -fsS --max-time 2 "$BASE/readyz" >/dev/null 2>&1; then
		break
	fi
	if [ "$(docker inspect -f '{{.State.Running}}' "$NAME" 2>/dev/null)" != true ]; then
		echo "container exited during startup:" >&2
		docker logs "$NAME" >&2 || true
		exit 1
	fi
	sleep 1
done
curl -fsS "$BASE/readyz"
echo

curl -fsS "$BASE/v1/chat/completions" \
	-H 'Content-Type: application/json' \
	-d '{"model":"smollm2-135m-instruct-q8-0","messages":[{"role":"user","content":"Say hello in one short sentence."}],"max_tokens":32}'
echo
