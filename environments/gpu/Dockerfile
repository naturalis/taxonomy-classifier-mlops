# GPU (CUDA) training environment for H3 CO1 model fine-tuning.
# The base image ships PyTorch + CUDA; H3 training dependencies are layered on top.
#
# The base tag is pinned by digest for reproducibility: the floating `:latest`
# for this repo currently ships torch 2.8 (cu126), but ai2-olmo (the OmniDNA
# backbone) requires torch<2.5. We therefore install a torch 2.2.2 / torchvision
# 0.17.2 (cu121) pair that ai2-olmo supports, and freeze it with a pip constraints
# file so no transitive dep can move torch/torchvision back out of sync (a mismatch
# breaks torchvision C++ ops, e.g. `operator torchvision::nms does not exist`, which
# in turn breaks `import transformers.modeling_utils`). A build-time import check
# fails the build fast if anything drifts.
FROM mcr.microsoft.com/azureml/curated/acpt-pytorch-2.2-cuda12.1@sha256:b6af59a31f0c191de7b1023afd7befd10b1b51c31af0ffa168d7c531e4cb3227

COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir torch==2.2.2 torchvision==0.17.2 --index-url https://download.pytorch.org/whl/cu121 \
 && printf 'torch==2.2.2\ntorchvision==0.17.2\n' > /tmp/constraints.txt \
 && pip install --no-cache-dir -c /tmp/constraints.txt -r /tmp/requirements.txt \
 && python -c "import torch, torchvision, olmo, einops; import transformers.modeling_utils; print('env-ok', torch.__version__, torchvision.__version__)"
