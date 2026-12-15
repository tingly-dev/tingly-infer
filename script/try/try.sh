#!/usr/bin/env bash
# One-command smoke test for a local model: fetch weights, build and start a
# standalone worker, then exercise /healthz, /v1/models and chat completions
# (blocking and streaming) with curl. Called by `task try:qwen` / `task try:hy`.
#
# Usage: script/try/try.sh qwen|hy [-dry-run] [-- worker flags...]
#
# Environment (set by the Taskfile, all overridable):
#   TRY_MODEL   GGUF path                 TRY_PORT    loopback port (18191)
#   TRY_LIB     -lib value (none, auto, dir)   TRY_TARGET  Task TARGET for build/llama
#   TRY_BIN     worker binary built by `task build TARGET=...`
#   TRY_TOKENS  max_tokens per request (128)   TRY_WAIT    seconds to wait for /healthz (300)
#   DRY_RUN=1   print steps and curl commands without running them
#   KEEP=1      leave the worker running after the tests
#   TINGLY_INFER_API_KEY  sent as a bearer token when set (the worker requires it then)
# No -u: macOS ships Bash 3.2, where "${empty[@]}" is an unbound variable.
set -eo pipefail

kind=${1:-}
case "$kind" in
qwen | hy) shift ;;
*)
	echo "usage: $0 qwen|hy [-dry-run] [-- worker flags...]" >&2
	exit 2
	;;
esac

dry=${DRY_RUN:-}
[ "$dry" = 0 ] && dry=
extra=()
for arg in "$@"; do
	case "$arg" in
	-dry-run | --dry-run) dry=1 ;;
	--) ;;
	*) extra+=("$arg") ;;
	esac
done

port=${TRY_PORT:-18191}
target=${TRY_TARGET:?TRY_TARGET is required}
bin=${TRY_BIN:?TRY_BIN is required}
tokens=${TRY_TOKENS:-128}
wait_secs=${TRY_WAIT:-300}
keep=${KEEP:-}
[ "$keep" = 0 ] && keep=
if [ "$kind" = qwen ]; then
	model=${TRY_MODEL:-.local/qwen.gguf}
	lib=${TRY_LIB:-none}
else
	model=${TRY_MODEL:-.local/hy-mt.gguf}
	lib=${TRY_LIB:-auto}
fi
base="http://127.0.0.1:$port"
log=".local/try-$kind-$port.log"
case "$port" in '' | *[!0-9]*)
	echo "PORT must be a number, got '$port'" >&2
	exit 2
	;;
esac

failures=0
pid=
step() { printf '\n==> %s\n' "$*"; }
fail() {
	printf 'FAIL: %s\n' "$*" >&2
	failures=$((failures + 1))
}
# show prints a command in copy-pasteable form.
show() {
	local a out='  $'
	for a in "$@"; do
		case "$a" in
		'' | *[!A-Za-z0-9_./:=@,+-]*) out+=" '${a//\'/\'\\\'\'}'" ;;
		*) out+=" $a" ;;
		esac
	done
	printf '%s\n' "$out"
}
run() {
	show "$@"
	[ -n "$dry" ] || "$@"
}

need() {
	command -v "$1" >/dev/null 2>&1 || {
		echo "missing required command: $1" >&2
		exit 2
	}
}
need curl
need jq

auth=()
if [ -n "${TINGLY_INFER_API_KEY:-}" ]; then
	auth=(-H "Authorization: Bearer $TINGLY_INFER_API_KEY")
fi

# curl_show prints a curl command with the bearer token redacted.
curl_show() {
	local args=("$@") i
	for i in "${!args[@]}"; do
		case "${args[$i]}" in "Authorization: Bearer "*) args[$i]='Authorization: Bearer $TINGLY_INFER_API_KEY' ;; esac
	done
	show curl "${args[@]}"
}

cleanup() {
	local status=$?
	if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
		if [ -n "$keep" ] && [ "${healthy:-}" = 1 ]; then
			printf '\nWorker left running: pid %s at %s (log %s). Stop it with: kill %s\n' "$pid" "$base/v1" "$log" "$pid"
		else
			printf '\nStopping worker (pid %s)\n' "$pid"
			kill "$pid" 2>/dev/null || true
			wait "$pid" 2>/dev/null || true
		fi
	fi
	exit "$status"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

# ---------------------------------------------------------------- prepare
if [ "$kind" = qwen ]; then
	step "Fetch Qwen2.5 0.5B Q8_0 to $model if missing (SHA-256 verified on download)"
	if [ -f "$model" ]; then
		echo "  found $model"
	else
		run task example:qwen:fetch MODEL="$model"
	fi
else
	step "Fetch HY-MT1.5 1.8B Q4_K_M to $model if missing (SHA-256 verified on download)"
	if [ -f "$model" ]; then
		echo "  found $model"
	else
		run task example:hy:fetch HY_MODEL="$model"
	fi
	if [ "$lib" = none ]; then
		echo "HY-MT needs llama.cpp; LIB=none is not supported" >&2
		exit 2
	fi
	step "Install and check llama.cpp for TARGET=$target"
	if [ "$lib" = auto ]; then
		run task llama:fetch TARGET="$target"
	fi
	run task llama:check TARGET="$target" LIB="$lib"
fi

step "Build worker for TARGET=$target"
run task build TARGET="$target"

# ---------------------------------------------------------------- start
step "Start worker on $base (log $log)"
show "$bin" -model "$model" -lib "$lib" -port "$port" "${extra[@]}"
if [ -z "$dry" ]; then
	# Any HTTP answer (even 401 from a worker with another key) means busy.
	if curl -s -o /dev/null --max-time 2 "$base/healthz"; then
		echo "port $port is already in use; stop that process or pick another PORT" >&2
		exit 1
	fi
	mkdir -p "$(dirname "$log")"
	"$bin" -model "$model" -lib "$lib" -port "$port" "${extra[@]}" >"$log" 2>&1 &
	pid=$!
fi

step "Wait for /healthz (up to ${wait_secs}s)"
curl_show -fsS "${auth[@]}" "$base/healthz"
if [ -z "$dry" ]; then
	deadline=$((SECONDS + wait_secs))
	until curl -fsS -o /dev/null "${auth[@]}" "$base/healthz" 2>/dev/null; do
		if ! kill -0 "$pid" 2>/dev/null; then
			echo "worker exited before becoming healthy; last log lines:" >&2
			tail -n 20 "$log" >&2
			exit 1
		fi
		if [ "$SECONDS" -ge "$deadline" ]; then
			echo "worker not healthy after ${wait_secs}s; last log lines:" >&2
			tail -n 20 "$log" >&2
			exit 1
		fi
		sleep 1
	done
	healthy=1
	echo "  ready (${SECONDS}s after start of script)"
fi

step "Read model ID from /v1/models"
curl_show -fsS "${auth[@]}" "$base/v1/models"
if [ -n "$dry" ]; then
	id='<id from /v1/models>'
else
	id=$(curl -fsS "${auth[@]}" "$base/v1/models" | jq -r '.data[0].id // empty')
	if [ -z "$id" ]; then
		echo "no model listed by /v1/models" >&2
		exit 1
	fi
	echo "  model: $id"
fi

# ---------------------------------------------------------------- chat
body() { # body PROMPT STREAM
	jq -cn --arg m "$id" --arg p "$1" --argjson n "$tokens" --argjson s "$2" \
		'{model:$m,messages:[{role:"user",content:$p}],max_tokens:$n,temperature:0,stream:$s}'
}

# chat NAME PROMPT EXPECT: blocking request, prints the answer and checks
# that it contains EXPECT.
chat() {
	local name=$1 prompt=$2 expect=$3 req out answer
	step "$name: non-streaming chat"
	req=$(body "$prompt" false)
	curl_show -fsS "${auth[@]}" "$base/v1/chat/completions" -H 'Content-Type: application/json' -d "$req"
	[ -z "$dry" ] || return 0
	if ! out=$(curl -fsS "${auth[@]}" "$base/v1/chat/completions" -H 'Content-Type: application/json' -d "$req"); then
		fail "$name: request failed"
		return
	fi
	answer=$(jq -r '.choices[0].message.content // empty' <<<"$out")
	printf '  Q: %s\n  A: %s\n' "${prompt//$'\n'/ }" "$answer"
	printf '  usage: %s\n' "$(jq -c '.usage // {}' <<<"$out")"
	if [ -z "$answer" ]; then
		fail "$name: empty answer"
	elif [[ "$answer" != *"$expect"* ]]; then
		fail "$name: answer does not contain '$expect'"
	fi
}

# stream NAME PROMPT EXPECT: SSE request, prints deltas as they arrive and
# checks for [DONE] plus EXPECT in the joined text.
stream() {
	local name=$1 prompt=$2 expect=$3 req raw text line done=
	step "$name: streaming chat"
	req=$(body "$prompt" true)
	curl_show -fsSN "${auth[@]}" "$base/v1/chat/completions" -H 'Content-Type: application/json' -d "$req"
	[ -z "$dry" ] || return 0
	raw=$(mktemp)
	printf '  A: '
	if ! curl -fsSN "${auth[@]}" "$base/v1/chat/completions" -H 'Content-Type: application/json' -d "$req" | tee "$raw" |
		while IFS= read -r line; do
			line=${line%$'\r'}
			case "$line" in
			'data: [DONE]' | '') ;;
			data:*) printf '%s' "$(jq -j '.choices[0].delta.content // empty' <<<"${line#data: }")" ;;
			esac
		done; then
		printf '\n'
		fail "$name: stream request failed"
		rm -f "$raw"
		return
	fi
	printf '\n'
	grep -q '^data: \[DONE\]' "$raw" && done=1
	text=$(sed -n 's/^data: //p' "$raw" | grep -v '^\[DONE\]' | jq -j '.choices[0].delta.content // empty') || true
	rm -f "$raw"
	if [ -z "$done" ]; then
		fail "$name: stream did not end with [DONE]"
	elif [ -z "$text" ]; then
		fail "$name: stream produced no text"
	elif [[ "$text" != *"$expect"* ]]; then
		fail "$name: streamed answer does not contain '$expect'"
	else
		echo "  [DONE] received"
	fi
}

hy_prompt() { # hy_prompt TARGET_LANGUAGE TEXT (format from script/example/hy)
	printf '将以下文本翻译为%s，注意只需要输出翻译后的结果，不要额外解释：\n\n%s' "$1" "$2"
}

if [ "$kind" = qwen ]; then
	chat "Qwen 中文问答" "中国的首都是哪里？" "北京"
	stream "Qwen 中文问答" "请用一句话介绍北京。" "北京"
else
	en2zh=$(hy_prompt 中文 "The weather is nice today, let's go for a walk in the park.")
	zh2en=$(hy_prompt 英文 "巴黎是法国的首都。")
	chat "HY EN→ZH" "$en2zh" "公园"
	chat "HY ZH→EN" "$zh2en" "Paris"
	stream "HY EN→ZH" "$en2zh" "公园"
	stream "HY ZH→EN" "$zh2en" "Paris"
fi

if [ -n "$dry" ]; then
	step "Dry run: nothing was started"
	exit 0
fi
if [ "$failures" -gt 0 ]; then
	printf '\n%d check(s) failed (worker log %s)\n' "$failures" "$log" >&2
	exit 1
fi
printf '\nAll checks passed for %s\n' "$id"
