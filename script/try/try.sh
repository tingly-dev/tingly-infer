#!/usr/bin/env bash
# Try a local model in two steps (Task: serve:qwen / serve:hy, curl:qwen / curl:hy).
#
#   serve: fetch weights if missing, install and check llama.cpp, build, then run the standalone worker in the foreground until Ctrl-C.
#   curl:  against a running worker, wait for /healthz, read the model ID from
#          /v1/models and run blocking and streaming chat checks with curl.
#
# Usage: script/try/try.sh serve|curl qwen|hy [-dry-run] [-- worker flags...]
#
# Environment (set by the Taskfile, all overridable):
#   TRY_MODEL   GGUF path (serve)               TRY_PORT    loopback port (18191)
#   TRY_LIB     -lib value: auto or dir         TRY_TARGET  Task TARGET for build/llama
#   TRY_BIN     worker binary built by `task build TARGET=...`
#   TRY_TOKENS  max_tokens per request (128)    TRY_WAIT    seconds curl waits for /healthz (120)
#   DRY_RUN=1   print steps and commands without running them
#   TINGLY_INFER_API_KEY  sent as a bearer token when set (the worker requires it then)
# No -u: macOS ships Bash 3.2, where "${empty[@]}" is an unbound variable.
set -eo pipefail

usage() {
	echo "usage: $0 serve|curl qwen|hy [-dry-run] [-- worker flags...]" >&2
	exit 2
}
mode=${1:-}
kind=${2:-}
case "$mode" in serve | curl) ;; *) usage ;; esac
case "$kind" in qwen | hy) ;; *) usage ;; esac
shift 2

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
case "$port" in '' | *[!0-9]*)
	echo "PORT must be a number, got '$port'" >&2
	exit 2
	;;
esac
tokens=${TRY_TOKENS:-128}
wait_secs=${TRY_WAIT:-120}
if [ "$kind" = qwen ]; then
	model=${TRY_MODEL:-.local/qwen.gguf}
else
	model=${TRY_MODEL:-.local/hy-mt.gguf}
fi
lib=${TRY_LIB:-auto}
base="http://127.0.0.1:$port"

# hfcache reads HF_ENDPOINT and the hub cache from the environment; show the
# values a fetch would use (same precedence: HF_HUB_CACHE, HF_HOME/hub, home).
hf_endpoint=${HF_ENDPOINT:-https://huggingface.co}
hf_cache=${HF_HUB_CACHE:-}
if [ -z "$hf_cache" ]; then
	if [ -n "${HF_HOME:-}" ]; then hf_cache="$HF_HOME/hub"; else hf_cache="$HOME/.cache/huggingface/hub"; fi
fi
hf_offline=
case "$(printf '%s' "${HF_HUB_OFFLINE:-}" | tr '[:upper:]' '[:lower:]')" in
1 | true | yes) hf_offline=' HF_HUB_OFFLINE=1' ;;
esac
hf_env="hfcache: HF_ENDPOINT=$hf_endpoint HF_HUB_CACHE=$hf_cache$hf_offline"

step() { printf '\n==> %s\n' "$*"; }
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
# The worker is on loopback: never route through http_proxy/all_proxy, or a
# proxy's reply looks like a busy port or a wrong server.
curl() { command curl --noproxy '*' "$@"; }

# ================================================================ serve
if [ "$mode" = serve ]; then
	target=${TRY_TARGET:?TRY_TARGET is required}
	bin=${TRY_BIN:?TRY_BIN is required}
	# Check the port first, before fetching or building. Any HTTP answer
	# (even 401 from a worker with another key) means busy.
	if [ -z "$dry" ] && code=$(curl -s -o /dev/null -w '%{http_code}' --max-time 2 "$base/healthz"); then
		echo "port $port is already in use (GET /healthz answered HTTP $code)." >&2
		echo "If it is already serving $kind, run: task curl:$kind PORT=$port" >&2
		echo "Otherwise stop it (find it with: lsof -iTCP:$port -sTCP:LISTEN) or pick another port: task serve:$kind PORT=18200" >&2
		exit 1
	fi
	if [ "$kind" = qwen ]; then
		step "Fetch Qwen2.5 0.5B Q8_0 to $model if missing (SHA-256 verified; $hf_env)"
		if [ -f "$model" ]; then echo "  found $model"; else run task example:qwen:fetch MODEL="$model"; fi
	else
		step "Fetch HY-MT1.5 1.8B Q4_K_M to $model if missing (SHA-256 verified; $hf_env)"
		if [ -f "$model" ]; then echo "  found $model"; else run task example:hy:fetch HY_MODEL="$model"; fi
	fi
	# There is no pure-Go engine: every model runs on llama.cpp.
	if [ "$lib" = none ]; then
		echo "the worker needs llama.cpp; LIB=none is not supported" >&2
		exit 2
	fi
	step "Install and check llama.cpp for TARGET=$target"
	[ "$lib" != auto ] || run task llama:fetch TARGET="$target"
	run task llama:check TARGET="$target" LIB="$lib"

	step "Build worker for TARGET=$target"
	run task build TARGET="$target"

	step "Serve on $base/v1 until Ctrl-C; test it from another terminal with: task curl:$kind PORT=$port"
	show "$bin" -model "$model" -lib "$lib" -port "$port" "${extra[@]}"
	[ -z "$dry" ] || exit 0
	# Re-check: the port may have been taken during fetch or build.
	if curl -s -o /dev/null --max-time 2 "$base/healthz"; then
		echo "port $port became busy during fetch/build; pick another PORT" >&2
		exit 1
	fi
	exec "$bin" -model "$model" -lib "$lib" -port "$port" "${extra[@]}"
fi

# ================================================================ curl
if [ "${#extra[@]}" -gt 0 ]; then
	echo "curl mode takes no worker flags (got: ${extra[*]}); pass them to task serve:$kind -- ..." >&2
	exit 2
fi
need jq
waiting=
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
	show curl --noproxy '*' "${args[@]}"
}

failures=0
fail() {
	printf 'FAIL: %s\n' "$*" >&2
	failures=$((failures + 1))
}

step "Wait for /healthz at $base (up to ${wait_secs}s)"
curl_show -fsS "${auth[@]}" "$base/healthz"
if [ -z "$dry" ]; then
	deadline=$((SECONDS + wait_secs))
	until code=$(curl -s -o /dev/null -w '%{http_code}' "${auth[@]}" "$base/healthz") && [ "$code" = 200 ]; do
		case "$code" in
		401 | 403)
			echo "worker on $port rejected the request (HTTP $code); set TINGLY_INFER_API_KEY to its key" >&2
			exit 1
			;;
		esac
		if [ "$SECONDS" -ge "$deadline" ]; then
			echo "no healthy worker on $base after ${wait_secs}s; start one with: task serve:$kind PORT=$port" >&2
			exit 1
		fi
		[ -n "$waiting" ] || echo "  waiting for a worker (start one in another terminal: task serve:$kind PORT=$port)"
		waiting=1
		sleep 1
	done
	echo "  ready"
fi

step "Read model ID from /v1/models"
curl_show -fsS "${auth[@]}" "$base/v1/models"
if [ -n "$dry" ]; then
	id='<id from /v1/models>'
else
	ids=$(curl -fsS "${auth[@]}" "$base/v1/models" | jq -r '.data[]?.id // empty') || ids=
	# Prefer the model of this kind when the worker serves several.
	if [ "$kind" = hy ]; then pattern='(^|[^a-z0-9])hy-mt'; else pattern='(^|[^a-z0-9])qwen'; fi
	id=$(grep -iE -m1 "$pattern" <<<"$ids" || true)
	if [ -z "$id" ]; then
		id=$(head -n1 <<<"$ids")
		[ -z "$id" ] || echo "  warning: no '$kind' model listed; testing $id" >&2
	fi
	if [ -z "$id" ]; then
		echo "no model listed by /v1/models" >&2
		exit 1
	fi
	echo "  model: $id"
fi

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
	step "Dry run: no request was sent"
	exit 0
fi
if [ "$failures" -gt 0 ]; then
	printf '\n%d check(s) failed\n' "$failures" >&2
	exit 1
fi
printf '\nAll checks passed for %s\n' "$id"
