#!/usr/bin/env bash
set -euo pipefail

# Change this if needed
CONDA_DIR="${HOME}/miniconda3"
INSTALLER="Miniconda3-latest-Linux-x86_64.sh"
INSTALLER_URL="https://repo.anaconda.com/miniconda/${INSTALLER}"

echo "==> Downloading Miniconda installer"
wget -q -O "${INSTALLER}" "${INSTALLER_URL}"

echo "==> Removing previous installation at ${CONDA_DIR} if it exists"
rm -rf "${CONDA_DIR}"

echo "==> Installing Miniconda in batch mode"
bash "${INSTALLER}" -b -p "${CONDA_DIR}"

echo "==> Initializing conda for bash"
"${CONDA_DIR}/bin/conda" init bash

echo "==> Enabling automatic yes to prompts"
"${CONDA_DIR}/bin/conda" config --set always_yes true

echo "==> Accepting Anaconda Terms of Service"
"${CONDA_DIR}/bin/conda" tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main
"${CONDA_DIR}/bin/conda" tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r

echo "==> Sourcing conda shell hook"
# shellcheck disable=SC1091
source "${CONDA_DIR}/etc/profile.d/conda.sh"

echo "==> Activating base environment"
conda activate base

echo "==> Conda version:"
conda --version

if [ -f environment.yml ]; then
    echo "==> Found environment.yml, creating environment"
    conda env create -f environment.yml
else
    echo "==> No environment.yml found, skipping environment creation"
fi

echo "==> Done"
echo "You may need to run: source ~/.bashrc"