# Build from the repository root:
#   docker build -t physhow-gen -f generation/Dockerfile .
#
# The launcher binds the repository at /opt/physhow.
FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive

# Blender bundles most of its libraries; these are the system ones it and MuJoCo link.
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates curl git ripgrep xz-utils ffmpeg \
        python3 python3-venv fontconfig fonts-dejavu-core libglvnd0 libegl1 libgl1 libgles2 libopengl0 \
        libglib2.0-0 libgomp1 libice6 libsm6 libx11-6 libxext6 libxfixes3 libxi6 libxkbcommon0 \
        libxrender1 libxxf86vm1 \
    && curl -fsSL https://deb.nodesource.com/setup_22.x | bash - \
    && apt-get install -y --no-install-recommends nodejs \
    && rm -rf /var/lib/apt/lists/* \
    && npm install -g @anthropic-ai/claude-code@2.1.303 @openai/codex@0.177.4

COPY pyproject.toml /opt/runtime/pyproject.toml
RUN python3 -m venv /opt/python \
    && /opt/python/bin/pip install --no-cache-dir uv \
    && /opt/python/bin/uv pip install --no-cache --python /opt/python/bin/python \
        -r /opt/runtime/pyproject.toml --extra generation

RUN mkdir -p /opt/blender \
    && curl -fsSL https://download.blender.org/release/Blender5.2/blender-5.2.0-linux-x64.tar.xz \
        | tar -xJ -C /opt/blender --strip-components=1 \
    && ln -s /opt/blender/blender /usr/local/bin/blender

# NVIDIA EGL vendor config so glvnd dispatches to libEGL_nvidia.so.0 under Docker --gpus and Apptainer --nv.
RUN mkdir -p /usr/share/glvnd/egl_vendor.d \
    && printf '{"file_format_version": "1.0.0", "ICD": {"library_path": "libEGL_nvidia.so.0"}}\n' \
        > /usr/share/glvnd/egl_vendor.d/10_nvidia.json \
    && mkdir -p /opt/physhow /work/.claude/skills /work/.agents/skills /home/agent /codex \
    && chmod -R a+rX /opt

ENV PATH="/opt/python/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin" \
    PYTHONPATH=/opt/physhow \
    PYTHONDONTWRITEBYTECODE=1 \
    PHYSHOW_BLENDER=/opt/blender/blender \
    MUJOCO_GL=egl \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,graphics,utility \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    DISABLE_AUTOUPDATER=1

WORKDIR /work
