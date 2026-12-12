# Site H100 stack + read-only llm-traits venv (vLLM 0.10.2, transformers 4.55, trl 0.21).
COT_CORE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
COT_ROOT="${COT_ROOT:-$(cd "$COT_CORE_DIR/.." && pwd)}"
export COT_ROOT
export SEC3_ROOT="${SEC3_ROOT:-$COT_ROOT}"

if [[ -z "${MODULEPATH:-}" ]] || [[ "$MODULEPATH" != *module-rh* ]]; then
  export MODULEPATH="/lustre/fshomisc/sup/hpe/pub/module-rh/modulefiles:/lustre/fshomisc/sup/modules-idris-env4/modulefiles/linux-rhel9-skylake_avx512${MODULEPATH:+:$MODULEPATH}"
fi
if ! command -v module >/dev/null 2>&1 && ! declare -F module >/dev/null 2>&1; then
  for f in /etc/profile.d/z_modules.sh /etc/profile.d/modules.sh /lustre/fshomisc/sup/spack_soft/environment-modules/4.3.1/gcc-11.3.1-wf7m7j6whgecysm2fm5n73sm4jg7txup/init/bash; do
    [[ -r $f ]] && source "$f" && break
  done
fi
module purge
if [[ "${SLURM_JOB_PARTITION:-gpu_p6}" == gpu_p5 ]]; then module load arch/a100; else module load arch/h100; fi
module load pytorch-gpu/py3/2.8.0
export PY=/lustre/fswork/projects/rech/tff/uul94gf/llm-traits/.venv/bin/python
# the venv sits on the H100 build of torch (sm_90 only); A100 nodes use their tree's own Python
[[ "${SLURM_JOB_PARTITION:-}" == gpu_p5 ]] && export PY=$(command -v python)
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONWARNINGS=ignore VLLM_LOGGING_LEVEL=WARNING
export HF_HOME=/dev/shm/hf_home_$USER MPLCONFIGDIR=/dev/shm/mpl_$USER TRITON_CACHE_DIR=/dev/shm/triton_$USER
export VLLM_CACHE_ROOT=/dev/shm/vllm_$USER TORCHINDUCTOR_CACHE_DIR=/dev/shm/inductor_$USER
export PYTHONPATH="$COT_ROOT:$COT_CORE_DIR:$COT_ROOT/sections/03_posttraining_and_rlvr_erosion:$COT_ROOT/sections/05_universal_circuit${PYTHONPATH:+:$PYTHONPATH}"
