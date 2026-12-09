#!/bin/bash
# Serve the fine-tuned model with vLLM on a Sophia compute node; connect with kb_chat.sh from
# any node (login or compute). Run it on a GPU node: an interactive one, or through vllm_serve.pbs.
#
#   vllm_server.sh                  start in the background, wait until it answers, then return
#   vllm_server.sh --foreground     stay attached (batch jobs; Ctrl-C stops it)
#   vllm_server.sh --stop           stop the server started from this node
#   vllm_server.sh --status         show where it runs and whether it answers
#   options: --name NAME (default gemma4-moab)  --model DIR|HF-id (default the merged fine-tune)
#            --port N (default: a free port)    --max-len N (default 32768)
#
# The server listens on all interfaces of the node, so login and other compute nodes can reach
# it, and answers only requests that carry the key in ~/.config/kb/vllm.key (made on first use,
# mode 600). Its address goes to ~/.config/kb/vllm-<name>.env, which kb_chat.sh reads. The
# home directory is shared by all nodes, so nothing needs copying.
set -euo pipefail

P=/lus/grand/projects/MOAB_App/vijaysm
BUNDLE=$P/ft-bundle-2026-11-19/ft-bundle-2026-11-19
VLLM_ENV=${VLLM_ENV:-$P/E3SM-RAG/vllm-env}
MODEL=${MODEL:-$BUNDLE/work/merged}
NAME=${NAME:-gemma4-moab}
PORT=${PORT:-}
MAX_LEN=${MAX_LEN:-32768}
TOOL_PARSER=${TOOL_PARSER-gemma4}   # tool calls for kb ask --mode single|multi; TOOL_PARSER= disables
CONF=$HOME/.config/kb
KEY_FILE=$CONF/vllm.key

action=start
foreground=0
while [ $# -gt 0 ]; do
    case $1 in
        --foreground) foreground=1 ;;
        --stop) action=stop ;;
        --status) action=status ;;
        --name) NAME=$2; shift ;;
        --model) MODEL=$2; shift ;;
        --port) PORT=$2; shift ;;
        --max-len) MAX_LEN=$2; shift ;;
        -h|--help) sed -n '2,15p' "$0"; exit 0 ;;
        *) echo "vllm_server.sh: unknown option $1 (try --help)" >&2; exit 2 ;;
    esac
    shift
done
ENDPOINT=$CONF/vllm-$NAME.env
LOG=${LOG:-$BUNDLE/work/vllm-$NAME.log}

# HTTP status of /v1/models at $1 with the key; the key goes through stdin, never on a command
# line (other users on a shared node can read command lines).
probe() {
    printf 'header = "Authorization: Bearer %s"\n' "$(cat "$KEY_FILE")" |
        curl -s -m 10 --noproxy '*' -K - -o /dev/null -w '%{http_code}' "$1/models" || true
}

if [ "$action" != start ]; then
    [ -f "$ENDPOINT" ] || { echo "no $NAME server recorded ($ENDPOINT)"; exit 1; }
    # shellcheck disable=SC1090
    source "$ENDPOINT"
    if [ "$action" = status ]; then
        code=$(probe "$KB_LLM_URL")
        echo "$NAME at $KB_LLM_URL (pid $KB_VLLM_PID${KB_VLLM_JOB:+, job $KB_VLLM_JOB}): HTTP ${code:-none}"
        [ "$code" = 200 ]; exit
    fi
    if [ "$KB_VLLM_HOST" != "$(hostname -f)" ]; then
        echo "$NAME runs on $KB_VLLM_HOST: stop it there${KB_VLLM_JOB:+, or qdel $KB_VLLM_JOB}" >&2
        exit 1
    fi
    kill "$KB_VLLM_PID" 2>/dev/null && echo "stopped $NAME (pid $KB_VLLM_PID)" || echo "$NAME was not running"
    rm -f "$ENDPOINT"
    exit 0
fi

command -v nvidia-smi >/dev/null && nvidia-smi -L >/dev/null 2>&1 ||
    { echo "vllm_server.sh: no GPU here; run it on a compute node (qsub -I, or qsub vllm_serve.pbs)" >&2; exit 1; }
[ -x "$VLLM_ENV/bin/vllm" ] || { echo "vllm_server.sh: no vLLM at $VLLM_ENV (docs/FINETUNE_SOPHIA.md)" >&2; exit 1; }

mkdir -p "$CONF"; chmod 700 "$CONF"
if [ ! -s "$KEY_FILE" ]; then
    (umask 077; python3 -c "import secrets; print(secrets.token_urlsafe(32))" > "$KEY_FILE")
fi
if [ -f "$ENDPOINT" ]; then
    # shellcheck disable=SC1090
    (source "$ENDPOINT"; [ "$(probe "$KB_LLM_URL")" = 200 ]) && {
        echo "vllm_server.sh: $NAME already answers at $(grep KB_LLM_URL "$ENDPOINT" | cut -d= -f2-);" \
             "stop it first (vllm_server.sh --stop on that node) or use --name" >&2; exit 1; }
fi

# by-gpu jobs share nodes: a fixed port can be taken, so pick a free one unless told.
PORT=${PORT:-$(python3 -c "import socket; s=socket.socket(); s.bind(('', 0)); print(s.getsockname()[1])")}
node=$(hostname -f)
url=http://$node:$PORT/v1

export HF_HOME=$P/E3SM-RAG/data/hf_cache HF_HUB_OFFLINE=1
export VLLM_API_KEY; VLLM_API_KEY=$(cat "$KEY_FILE")   # vLLM reads the key from the environment
args=(serve "$MODEL" --served-model-name "$NAME" --host 0.0.0.0 --port "$PORT"
      --max-model-len "$MAX_LEN" --gpu-memory-utilization 0.90)
[ -n "$TOOL_PARSER" ] && args+=(--enable-auto-tool-choice --tool-call-parser "$TOOL_PARSER")

write_endpoint() {  # $1 = pid
    (umask 077; cat > "$ENDPOINT" <<EOF
KB_VLLM_HOST=$node
KB_LLM_URL=$url
KB_LLM_MODEL=$NAME
KB_VLLM_PID=$1
KB_VLLM_JOB=${PBS_JOBID:-}
EOF
    )
}

echo "=== $NAME ($MODEL) on $node:$PORT${PBS_JOBID:+, job $PBS_JOBID}, $(date)"
echo "connect from any node: $(dirname "$(readlink -f "$0")")/kb_chat.sh   (log: $LOG)"

if [ "$foreground" = 1 ]; then
    "$VLLM_ENV/bin/vllm" "${args[@]}" > >(tee "$LOG") 2>&1 &
    pid=$!
    write_endpoint "$pid"
    trap 'rm -f "$ENDPOINT"; kill "$pid" 2>/dev/null || true' EXIT INT TERM
    wait "$pid"
fi

nohup "$VLLM_ENV/bin/vllm" "${args[@]}" > "$LOG" 2>&1 &
pid=$!
write_endpoint "$pid"
echo -n "loading (about 4 min)"
until [ "$(probe "http://localhost:$PORT/v1")" = 200 ]; do
    if ! kill -0 "$pid" 2>/dev/null; then
        echo; echo "vllm_server.sh: vLLM exited; last lines of $LOG:" >&2
        grep -v '^\s*$' "$LOG" | tail -15 >&2
        rm -f "$ENDPOINT"
        exit 1
    fi
    echo -n .; sleep 10
done
echo; echo "ready: $url (pid $pid). Stop with: $0 --stop"
