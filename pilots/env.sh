# Site H100 stack + the llm-traits venv (vLLM 0.10.2, transformers 4.55, trl 0.21), used read-only.
if ! command -v module >/dev/null 2>&1 && ! declare -F module >/dev/null 2>&1; then
  for f in /etc/profile.d/z_modules.sh /usr/share/lmod/lmod/init/bash /etc/profile.d/modules.sh; do
    [[ -r $f ]] && source $f && break
  done
fi
module purge
module load arch/h100
module load pytorch-gpu/py3/2.8.0
export PY=/lustre/fswork/projects/rech/tff/uul94gf/llm-traits/.venv/bin/python
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONWARNINGS=ignore VLLM_LOGGING_LEVEL=WARNING
export HF_HOME=/dev/shm/hf_home_$USER MPLCONFIGDIR=/dev/shm/mpl_$USER TRITON_CACHE_DIR=/dev/shm/triton_$USER
export VLLM_CACHE_ROOT=/dev/shm/vllm_$USER TORCHINDUCTOR_CACHE_DIR=/dev/shm/inductor_$USER
export PYTHONPATH=$PILOT_ROOT${PYTHONPATH:+:$PYTHONPATH}
