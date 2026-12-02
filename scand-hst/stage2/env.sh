# Source this before running Stage 2 TensorFlow code:  source scand-hst/stage2/env.sh
# TensorFlow 2.21 + tf-keras (legacy Keras 2, which HST was written for). The CUDA libraries come from pip packages and are not on
# the default loader path, so TensorFlow silently falls back to CPU unless LD_LIBRARY_PATH is set.
source ~/venvs/stage2/bin/activate
SP=$(python -c "import site;print(site.getsitepackages()[0])")
export LD_LIBRARY_PATH=$(ls -d $SP/nvidia/*/lib | tr '\n' ':')$LD_LIBRARY_PATH
export TF_USE_LEGACY_KERAS=1
export TF_CPP_MIN_LOG_LEVEL=2
export PYTHONPATH=/home/nail/Noel/social-nav/human-scene-transformer:/home/nail/Noel/social-nav/scand-hst:/home/nail/Noel/social-nav/scand-hst/stage2:$PYTHONPATH
