# Lightweight agent sandbox for LLM policy evaluation (`physhow.eval.llm`):
#   docker build -t physhow-eval physhow/eval/llm
#
# The CLI itself keeps network access to reach its model API and the host episode MCP server.
# bash runs in its own empty network namespace without the CLI credential, so commands run by
# the model cannot reach the episode server or external hosts.
FROM python:3.12-slim

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl \
    && curl -fsSL https://deb.nodesource.com/setup_22.x | bash - \
    && apt-get install -y --no-install-recommends nodejs \
    && rm -rf /var/lib/apt/lists/* \
    && npm install -g @anthropic-ai/claude-code@2.1.303 @openai/codex@0.177.4

RUN pip install --no-cache-dir \
        numpy==2.5.3 scipy==1.18.0 pillow==12.3.0 opencv-python-headless==5.0.0.93

RUN mv /usr/bin/bash /usr/libexec/bash \
    && printf '#!/bin/sh\nexec env -u CLAUDE_CODE_OAUTH_TOKEN unshare --net --map-current-user /usr/libexec/bash "$@"\n' \
        > /usr/bin/bash \
    && chmod 755 /usr/bin/bash \
    && mkdir -p /scratch /observations /claude /codex

ENV DISABLE_AUTOUPDATER=1
WORKDIR /scratch
