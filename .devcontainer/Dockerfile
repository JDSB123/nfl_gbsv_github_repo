FROM python:3.14-slim-bookworm

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    UV_LINK_MODE=copy

# Node.js (required by Azure Functions Core Tools and Azurite), PowerShell (repo
# bootstrap/stop scripts are pwsh), git, and standard build/runtime prerequisites.
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        curl \
        ca-certificates \
        gnupg \
        lsb-release \
        git \
    && curl -fsSL https://deb.nodesource.com/setup_20.x | bash - \
    && apt-get install -y --no-install-recommends nodejs \
    && curl -fsSL https://packages.microsoft.com/keys/microsoft.asc | gpg --dearmor -o /usr/share/keyrings/microsoft.gpg \
    && echo "deb [arch=amd64 signed-by=/usr/share/keyrings/microsoft.gpg] https://packages.microsoft.com/repos/microsoft-debian-bookworm-prod bookworm main" \
        > /etc/apt/sources.list.d/microsoft.list \
    && echo "deb [arch=amd64 signed-by=/usr/share/keyrings/microsoft.gpg] https://packages.microsoft.com/repos/azure-cli/ bookworm main" \
        > /etc/apt/sources.list.d/azure-cli.list \
    && apt-get update \
    && apt-get install -y --no-install-recommends powershell azure-cli \
    && curl -fsSL https://aka.ms/install-azd.sh | bash \
    && apt-get purge -y gnupg lsb-release \
    && rm -rf /var/lib/apt/lists/*

# Pin the same Functions Core Tools and Azurite versions declared in
# .tools/functions-core-tools/package.json so container and host behavior match.
RUN npm install -g \
        azure-functions-core-tools@4.11.0 \
        azurite@3.36.0 \
    && npm cache clean --force

RUN pip install --no-cache-dir uv

WORKDIR /workspace
