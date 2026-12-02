# CODa-16 PV-RCNN build record (2026-11-05)

Source: github.com/ut-amrl/coda-models @ `c9a12d740e55c8794da32d71e8cf30af8cefcff8` (Apache-2.0), copied to `~/lidar_work/coda-models` and patched with `coda_models_c9a12d7_torch2_compat.patch` (13 files, mechanical only):
- removed `#include <THC/THC.h>` and the unused `extern THCState *state;` (pointnet2_batch/stack: ball_query, group_points, interpolate, sampling, voxel_query)
- `.data<T>()` -> `.data_ptr<T>()`, `.type().is_cuda()` -> `.is_cuda()`, `AT_CHECK` -> `TORCH_CHECK` in the CUDA op wrappers (iou3d_nms, roiaware_pool3d, roipoint_pool3d, pointnet2)

Environment `~/venvs/lidardets` (Python 3.10): torch 2.14.1+cu130, spconv-cu126 2.3.8, cumm-cu126 0.7.11, numpy 1.26.4 (setup.py pins numpy<=1.21; ignored), nvidia-cuda-nvcc 13.0.88 + nvidia-nvvm 13.0.88 + nvidia-cuda-crt 13.0.88 + nvidia-cuda-cccl 13.0.* (nvvm/crt 13.5 mismatched ptxas 13.0 -> "Unsupported .version 9.5"), pip.
`~/lidar_work/cuda_home` = bin/include symlinks into site-packages/nvidia/cu13, `lib64` a real dir of symlinks plus `libcudart.so -> libcudart.so.13`.
Build (the approved command, run in `~/lidar_work/coda-models`):
`PIP_NO_DEPS=1 PIP_NO_BUILD_ISOLATION=0 CUDA_HOME=~/lidar_work/cuda_home TORCH_CUDA_ARCH_LIST=12.0 MAX_JOBS=6 LIBRARY_PATH=~/lidar_work/cuda_home/lib64 PATH=~/lidar_work/cuda_home/bin:$PATH python setup.py develop`  -> pcdet-0.5.0+c9a12d7 (sm_120).
The permission check did NOT deny the approved command; the failures were environment issues (pip missing from the uv venv, pip build isolation without torch, pip resolving the numpy<=1.21 pin, mismatched nvvm, missing libcudart.so symlink, missing CCCL headers).
Checkpoint: https://web.corral.tacc.utexas.edu/texasrobotics/web_CODa/pretrained_models/16channel/coda16_allclass_bestoracle.pth (162,609,251 bytes, sha256 d3dd8e00087bf66805c4...; differs from the 32-channel file a1fe82a245523dbba406...); config `tools/cfgs/da-coda-coda_models/waymocenterhead/pvrcnn_allclass16full_finetune_headfull.yaml`; loads with 0 missing / 0 unexpected keys; class 'Pedestrian' of 56.
