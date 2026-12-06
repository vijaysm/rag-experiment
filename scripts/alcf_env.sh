# Source this to use the ALCF inference service from a Sophia/Polaris login or compute node:
#     export ALCF_AI_TOKEN=<token>      # never commit it; see docs/ALCF_INFERENCE.md
#     source scripts/alcf_env.sh [model]
# In a batch job, either pass the token from the submitting shell: qsub -v ALCF_AI_TOKEN job.pbs
# (with no value, -v copies the variable, so the token never appears on a command line), or
# authenticate once with ALCF's inference_auth_token.py (in $HOME, or set ALCF_AUTH_SCRIPT) and
# the job fetches a fresh token itself.

# Compute nodes reach the internet only through the ALCF proxy; login nodes connect directly.
if [ -n "${PBS_JOBID:-}" ]; then
    export https_proxy="${https_proxy:-http://proxy.alcf.anl.gov:3128}"
    export http_proxy="${http_proxy:-http://proxy.alcf.anl.gov:3128}"
    export no_proxy="${no_proxy:-localhost,127.0.0.1}"
else
    # Login node: go direct even if the login shell exports a proxy (the proxy has refused
    # CONNECT from login nodes with "Tunnel connection failed: 403 Forbidden").
    export no_proxy="${no_proxy:+$no_proxy,}inference-api.alcf.anl.gov"
    export NO_PROXY="$no_proxy"
fi

# No token in the environment: ask ALCF's helper for a fresh one. It refreshes from the Globus
# login saved by `python inference_auth_token.py authenticate` (once, valid ~6 months), so jobs
# need no token passed in. The token stays in this shell's environment only.
ALCF_AUTH_SCRIPT="${ALCF_AUTH_SCRIPT:-$HOME/inference_auth_token.py}"
if [ -z "${ALCF_AI_TOKEN:-}" ] && [ -f "$ALCF_AUTH_SCRIPT" ]; then
    ALCF_AI_TOKEN=$(python "$ALCF_AUTH_SCRIPT" get_access_token 2>/dev/null | tail -n 1) && export ALCF_AI_TOKEN
fi

if [ -z "${ALCF_AI_TOKEN:-}" ]; then
    echo "alcf_env.sh: ALCF_AI_TOKEN is not set, and no token came from $ALCF_AUTH_SCRIPT." >&2
    echo "  export ALCF_AI_TOKEN=<token>, or authenticate once with ALCF's helper (docs/ALCF_INFERENCE.md)." >&2
    return 1 2>/dev/null || exit 1
fi

export ALCF_INFERENCE_URL="${ALCF_INFERENCE_URL:-https://inference-api.alcf.anl.gov/resource_server/sophia/vllm/v1}"

# Check the token before any work: an expired one (they last ~48 h) otherwise turns every answer
# into an HTTP 401 error. list-endpoints needs a valid token but runs no model. The header goes
# through stdin, so the token is not on a command line. Skip with ALCF_SKIP_TOKEN_CHECK=1.
if [ -z "${ALCF_SKIP_TOKEN_CHECK:-}" ]; then
    _alcf_code=$(printf 'header = "Authorization: Bearer %s"\n' "$ALCF_AI_TOKEN" | curl -s -m 30 -K - \
        -o /dev/null -w '%{http_code}' "${ALCF_INFERENCE_URL%%/resource_server/*}/resource_server/list-endpoints")
    case "$_alcf_code" in
        401|403)
            echo "alcf_env.sh: ALCF_AI_TOKEN is expired or invalid (HTTP $_alcf_code). Get a new one:" >&2
            echo "  python inference_auth_token.py get_access_token   (see docs/ALCF_INFERENCE.md)" >&2
            unset _alcf_code
            return 1 2>/dev/null || exit 1 ;;
        200) ;;
        *) echo "alcf_env.sh: warning: token check got HTTP ${_alcf_code:-none} (service or proxy problem?)" >&2 ;;
    esac
    unset _alcf_code
fi

# kb ask (agents), kb ask --mode rag, kb eval --answers, kb eval-answers
export KB_LLM_PROVIDER=alcf
export KB_LLM_BASE_URL="$ALCF_INFERENCE_URL"
export KB_LLM_MODEL="${1:-${KB_LLM_MODEL:-google/gemma-4-31B-it}}"
# Judge for kb eval-answers: a different, larger model than the one being judged.
export KB_JUDGE_PROVIDER=alcf KB_JUDGE_BASE_URL="$ALCF_INFERENCE_URL"
export KB_JUDGE_MODEL="${KB_JUDGE_MODEL:-meta-llama/Llama-3.3-70B-Instruct}"
# Only public passages are sent to the service unless you widen this deliberately.
export KB_ACL_GROUPS="${KB_ACL_GROUPS:-public}"

# Fine-tuning bundle judge (tools/judge_answers.py reads JUDGE_*). Always the ALCF service here:
# a JUDGE_URL left in the shell (e.g. the bundle README's http://localhost:8001/v1) would get the
# ALCF token and fail through the proxy. Choose the judge model with KB_JUDGE_MODEL.
export JUDGE_URL="$ALCF_INFERENCE_URL"
export JUDGE_MODEL="$KB_JUDGE_MODEL"
export JUDGE_API_KEY="$ALCF_AI_TOKEN"

echo "ALCF inference: $KB_LLM_MODEL (judge $KB_JUDGE_MODEL) via $ALCF_INFERENCE_URL$( [ -n "${PBS_JOBID:-}" ] && echo " (proxy $https_proxy)" || echo " (direct)")"
