#!/bin/bash
# Judge every answer set in the bundle with the ALCF judge, plus the bundle's own Gemma 3
# baseline, so all are graded by the same judge. Needs ALCF_AI_TOKEN.
#   bash judge_all.sh                                # judge meta-llama/Llama-3.3-70B-Instruct
#   KB_JUDGE_MODEL=openai/gpt-oss-120b bash judge_all.sh   # another judge; files get its name
# Sets that already have non-empty verdicts for this judge are skipped.
set -e
source /lus/grand/projects/MOAB_App/vijaysm/E3SM-RAG-integrate/scripts/alcf_env.sh
PY=/lus/grand/projects/MOAB_App/vijaysm/E3SM-RAG/conda-e3sm-rag/bin/python
cd /lus/grand/projects/MOAB_App/vijaysm/ft-bundle-2026-11-19/ft-bundle-2026-11-19
# Llama-3.3-70B keeps the original file names (work/judge-baseline.jsonl was made with it).
case "$JUDGE_MODEL" in
    meta-llama/Llama-3.3-70B-Instruct) jtag="" ;;
    *) jtag="-by-$(echo "${JUDGE_MODEL##*/}" | tr '/:' '__')" ;;
esac
# Reasoning judges (gpt-oss) spend tokens thinking before the verdict: give them room.
case "$JUDGE_MODEL" in *gpt-oss*) export JUDGE_MAX_TOKENS=${JUDGE_MAX_TOKENS:-2000} ;; esac
sets=(work/answers-*.jsonl baseline/gemma3-4b-ollama_teacher_answers.jsonl)
for answers in "${sets[@]}"; do
  name=$(basename "$answers" .jsonl); name=${name#answers-}
  # answers-<tag>@<set>.jsonl came from another question set (eval_ft.pbs QUESTIONS=...).
  refs=repo/eval/teacher_heldout.yaml
  [[ $name == *@* ]] && refs=/lus/grand/projects/MOAB_App/vijaysm/E3SM-RAG-integrate/eval/${name#*@}.yaml
  [[ $answers == baseline/* ]] && name=baseline
  out=work/judge-$name$jtag.jsonl
  if [ -s "$out" ]; then echo "=== $out exists, skipped"; continue; fi
  echo "=== judging $answers with $JUDGE_MODEL -> $out"
  $PY tools/judge_answers.py "$answers" "$refs" --out "$out"
done
