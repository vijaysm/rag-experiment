#!/bin/bash
# Talk to the model that vllm_server.sh serves, from any Sophia node (login or compute).
#
#   kb_chat.sh                          a conversation (kb chat): /sources, /reset, /quit
#   kb_chat.sh ask "question" [-k 8]    one question (kb ask --mode rag)
#   kb_chat.sh --name NAME ...          a server started with vllm_server.sh --name NAME
#   kb_chat.sh --check                  only check that the server answers
# Other options go to kb chat / kb ask (e.g. --history 6, --no-rewrite, -k 12).
# Environment: KB_DB (default: the bundle's index), KB_ACL_GROUPS (default public).
#
# The server's address comes from ~/.config/kb/vllm-<name>.env, written by vllm_server.sh.
# Requests to the server's node bypass the ALCF proxy (which cannot reach compute nodes).
set -euo pipefail

P=/lus/grand/projects/MOAB_App/vijaysm
BUNDLE=$P/ft-bundle-2026-11-19/ft-bundle-2026-11-19
KB_REPO=${KB_REPO:-$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)}
KB_DB=$(readlink -f "${KB_DB:-$BUNDLE/work/kb-eval.sqlite}")   # absolute: the script changes directory
NAME=gemma4-moab
CONF=$HOME/.config/kb

cmd=chat
check=0
pass=()
while [ $# -gt 0 ]; do
    case $1 in
        --name) NAME=$2; shift ;;
        --check) check=1 ;;
        ask) cmd=ask ;;
        -h|--help) sed -n '2,12p' "$0"; exit 0 ;;
        *) pass+=("$1") ;;
    esac
    shift
done

ENDPOINT=$CONF/vllm-$NAME.env
[ -f "$ENDPOINT" ] || { echo "kb_chat.sh: no $NAME server running. On a compute node run" \
    "$(dirname "$0")/vllm_server.sh, or qsub vllm_serve.pbs" >&2; exit 1; }
# shellcheck disable=SC1090
source "$ENDPOINT"
export KB_LLM_PROVIDER=chat KB_LLM_URL KB_LLM_MODEL
KB_LLM_API_KEY=$(cat "$CONF/vllm.key"); export KB_LLM_API_KEY
# Direct connection to the server's node: long and short host name, plus localhost.
export no_proxy="${no_proxy:+$no_proxy,}localhost,127.0.0.1,$KB_VLLM_HOST,${KB_VLLM_HOST%%.*}"
export NO_PROXY=$no_proxy

code=$(printf 'header = "Authorization: Bearer %s"\n' "$KB_LLM_API_KEY" |
       curl -s -m 10 --noproxy '*' -K - -o /dev/null -w '%{http_code}' "$KB_LLM_URL/models" || true)
case $code in
    200) ;;
    401|403) echo "kb_chat.sh: $KB_LLM_URL refused the key in $CONF/vllm.key (HTTP $code);" \
                  "restart the server so both use the same key" >&2; exit 1 ;;
    *) echo "kb_chat.sh: no answer from $KB_LLM_URL (HTTP ${code:-none}). The server may still be" \
            "loading (about 4 min) or has stopped${KB_VLLM_JOB:+ (qstat $KB_VLLM_JOB)};" \
            "its log is $BUNDLE/work/vllm-$NAME.log" >&2; exit 1 ;;
esac
if [ "$check" = 1 ]; then echo "$KB_LLM_MODEL answers at $KB_LLM_URL"; exit 0; fi

set +u   # conda's activate scripts use unset variables
source /soft/applications/conda/2026-06-08/mconda3/etc/profile.d/conda.sh
conda activate "$P/E3SM-RAG/conda-e3sm-rag"
set -u
# This checkout's code (it has kb chat), not the one the env's `kb` command was installed from.
export PYTHONPATH="$KB_REPO/src${PYTHONPATH:+:$PYTHONPATH}"
export KB_ACL_GROUPS=${KB_ACL_GROUPS:-public}
export HF_HOME=$P/E3SM-RAG/data/hf_cache HF_HUB_OFFLINE=1
# Dense vectors only if the index has them, as in the eval jobs.
nvec=$(python -c "import sqlite3,sys; print(sqlite3.connect(sys.argv[1]).execute('select count(*) from vectors').fetchone()[0])" "$KB_DB" 2>/dev/null || echo 0)
if [[ $nvec != 0 && -z ${KB_EMBED_MODEL:-} ]]; then export KB_EMBED_MODEL=BAAI/bge-m3; fi

echo "$KB_LLM_MODEL at $KB_LLM_URL, index $KB_DB, passages: $KB_ACL_GROUPS"
cd "$KB_REPO"   # kb reads config/domains relative to the working directory
if [ "$cmd" = ask ]; then
    exec python -m kb_assistant.cli --db "$KB_DB" ask --mode rag "${pass[@]}"
fi
exec python -m kb_assistant.cli --db "$KB_DB" chat "${pass[@]}"
