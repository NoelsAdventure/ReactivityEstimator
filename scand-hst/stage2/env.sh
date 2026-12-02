# Source this before running Stage 2 TensorFlow code:  source scand-hst/stage2/env.sh
# TensorFlow 2.21 + tf-keras (legacy Keras 2, which HST was written for). The CUDA libraries come from pip packages and are not on
# the default loader path, so TensorFlow silently falls back to CPU unless LD_LIBRARY_PATH is set.
source ${VENVS:-$HOME/venvs}/stage2/bin/activate
SP=$(python -c "import site;print(site.getsitepackages()[0])")
export LD_LIBRARY_PATH=$(ls -d $SP/nvidia/*/lib | tr '\n' ':')$LD_LIBRARY_PATH
export TF_USE_LEGACY_KERAS=1
export TF_CPP_MIN_LOG_LEVEL=2
_SN_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)   # repo root (social-nav/)
export PYTHONPATH=$_SN_ROOT/human-scene-transformer:$_SN_ROOT/scand-hst:$_SN_ROOT/scand-hst/stage2:$PYTHONPATH
