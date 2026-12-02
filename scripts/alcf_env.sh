# Source this to use the ALCF inference service from a Sophia/Polaris login or compute node:
#     export ALCF_AI_TOKEN=<token>      # never commit it; see docs/ALCF_INFERENCE.md
#     source scripts/alcf_env.sh [model]
# In a batch job, pass the token from the submitting shell: qsub -v ALCF_AI_TOKEN job.pbs
# (with no value, -v copies the variable, so the token never appears on a command line).

if [ -z "${ALCF_AI_TOKEN:-}" ]; then
    echo "alcf_env.sh: ALCF_AI_TOKEN is not set." >&2
    echo "  Get a token (docs/ALCF_INFERENCE.md), then: export ALCF_AI_TOKEN=<token>" >&2
    return 1 2>/dev/null || exit 1
fi

# Compute nodes reach the internet only through the ALCF proxy; login nodes connect directly.
if [ -n "${PBS_JOBID:-}" ]; then
    export https_proxy="${https_proxy:-http://proxy.alcf.anl.gov:3128}"
    export http_proxy="${http_proxy:-http://proxy.alcf.anl.gov:3128}"
    export no_proxy="${no_proxy:-localhost,127.0.0.1}"
fi

export ALCF_INFERENCE_URL="${ALCF_INFERENCE_URL:-https://inference-api.alcf.anl.gov/resource_server/sophia/vllm/v1}"

# kb ask (agents), kb ask --mode rag, kb eval --answers, kb eval-answers
export KB_LLM_PROVIDER=alcf
export KB_LLM_BASE_URL="$ALCF_INFERENCE_URL"
export KB_LLM_MODEL="${1:-${KB_LLM_MODEL:-google/gemma-4-31B-it}}"
# Judge for kb eval-answers: a different, larger model than the one being judged.
export KB_JUDGE_PROVIDER="${KB_JUDGE_PROVIDER:-alcf}"
export KB_JUDGE_BASE_URL="${KB_JUDGE_BASE_URL:-$ALCF_INFERENCE_URL}"
export KB_JUDGE_MODEL="${KB_JUDGE_MODEL:-meta-llama/Llama-3.3-70B-Instruct}"
# Only public passages are sent to the service unless you widen this deliberately.
export KB_ACL_GROUPS="${KB_ACL_GROUPS:-public}"

# Fine-tuning bundle judge (tools/judge_answers.py reads JUDGE_*).
export JUDGE_URL="${JUDGE_URL:-$ALCF_INFERENCE_URL}"
export JUDGE_MODEL="${JUDGE_MODEL:-$KB_JUDGE_MODEL}"
export JUDGE_API_KEY="$ALCF_AI_TOKEN"

echo "ALCF inference: $KB_LLM_MODEL (judge $KB_JUDGE_MODEL) via $ALCF_INFERENCE_URL${https_proxy:+ (proxy $https_proxy)}"
