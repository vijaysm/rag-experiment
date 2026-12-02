# GPU Access on Sophia (ALCF)

## Interactive (requires terminal, not via OpenCode)
You are on sophia-login. Interactive `qsub -I` needs a TTY; request via SSH with terminal:

```bash
ssh sophia.alcf.anl.gov
# On login node:
qsub -I -q single-gpu -l select=1:ngpus=1:ncpus=16:mem=64gb -l walltime=02:00:00 -l filesystems=home:eagle -A MOAB_App
# Or debug single-node:
qsub -I -q single-node -l select=1:ngpus=1 -l walltime=01:00:00 -A MOAB_App
# For multi-GPU training:
qsub -I -q by-gpu -l select=1:system=sophia:ngpus=4:ncpus=128:mem=480gb -l walltime=04:00:00 -A MOAB_App
# Inside allocated node:
cd /lus/grand/projects/MOAB_App/vijaysm/E3SM-RAG
source conda-e3sm-rag/etc/profile.d/conda.sh; conda activate conda-e3sm-rag
export KB_EMBED_MODEL=BAAI/bge-m3; python -m kb_assistant.cli ingest --embed
python finetune/train_lora.py --smoke  # CPU test
python finetune/train_lora.py --model google/gemma-3-1b-it --max-steps 200 --dtype bfloat16
```

Batch (works from OpenCode):

```bash
qsub scripts/build_vectors.pbs   # 201786 queued Q
qsub scripts/train_lora.pbs
qstat -u vijaysm; qstat -Q
```

Check logs: `tail -f logs/embed.log logs/train.e`

Auth for Confluence private: `export CONFLUENCE_TOKEN=...` before ingest.
