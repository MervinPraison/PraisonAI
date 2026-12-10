#!/bin/bash
#
# Build the `praison_env` conda environment for praisonai-train.
#
# Detection runs first and has no side effects. Set PRAISONAI_SETUP_DRY_RUN=1 to
# print what would be installed (OS, CPU architecture, GPU, compute capability,
# driver CUDA, PyTorch wheel index, package list) and exit before touching
# anything.

# --- Detection (no side effects) -------------------------------------------

# "a" >= "b" for major.minor versions, compared numerically (12.10 > 12.8).
ver_ge() {
    local a_major a_minor b_major b_minor
    a_major="${1%%.*}"; a_minor="${1#*.}"; [ "$a_minor" = "$1" ] && a_minor=0
    b_major="${2%%.*}"; b_minor="${2#*.}"; [ "$b_minor" = "$2" ] && b_minor=0
    a_minor="${a_minor%%.*}"; b_minor="${b_minor%%.*}"
    [ "$a_major" -gt "$b_major" ] && return 0
    [ "$a_major" -lt "$b_major" ] && return 1
    [ "$a_minor" -ge "$b_minor" ]
}

# What GPU is actually here?
#
# Every Linux host used to get one fixed CUDA build regardless of hardware. On
# an AMD box or a Blackwell card that produces a working-LOOKING environment
# which fails at the first kernel; on a CPU-only host it installs a CUDA build
# that can never run. Probe before choosing.
detect_accelerator() {
    if command -v nvidia-smi &> /dev/null && nvidia-smi -L 2>/dev/null | grep -q GPU; then
        echo "cuda"; return
    fi
    # nvidia-smi can be absent on a machine that does have the driver.
    local procdir="${PRAISONAI_NVIDIA_PROC_DIR:-/proc/driver/nvidia/gpus}"
    if [ -d "$procdir" ] && [ -n "$(ls -A "$procdir" 2>/dev/null)" ]; then
        echo "cuda"; return
    fi
    if command -v rocminfo &> /dev/null || command -v amd-smi &> /dev/null; then
        echo "rocm"; return
    fi
    echo "cpu"
}

# Compute capability of the first GPU, e.g. "12.1" (GB10 / DGX Spark), "8.6".
detect_compute_cap() {
    command -v nvidia-smi &> /dev/null || return 0
    nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null \
        | head -n 1 | tr -d '[:space:]'
}

# Highest CUDA version the installed driver supports, e.g. "13.0".
detect_driver_cuda() {
    command -v nvidia-smi &> /dev/null || return 0
    nvidia-smi 2>/dev/null \
        | sed -n 's/.*CUDA Version: *\([0-9][0-9]*\.[0-9][0-9]*\).*/\1/p' | head -n 1
}

# PyTorch wheel index by GPU generation and driver. The first row that fits wins:
#   min_compute_cap  min_driver_cuda  index
# Blackwell (sm_100 / sm_120 / sm_121) has kernels only in cu128 and newer;
# older cards (Volta to Hopper) use cu126, or cu124 on an older driver.
# Add a row when PyTorch publishes a new CUDA build; nothing else changes.
TORCH_INDEX_TABLE="
10.0 13.0 cu130
10.0 12.8 cu128
0.0  12.6 cu126
0.0  12.4 cu124
"

pick_torch_index() {
    local cap="$1" driver="$2" row_cap row_driver row_index
    [ -n "$cap" ] || cap="0.0"
    [ -n "$driver" ] || return 0
    while read -r row_cap row_driver row_index; do
        [ -n "$row_index" ] || continue
        if ver_ge "$cap" 10.0 && ! ver_ge "$row_cap" 10.0; then
            continue  # Older CUDA wheels cannot run on Blackwell.
        fi
        if ver_ge "$cap" "$row_cap" && ver_ge "$driver" "$row_driver"; then
            echo "$row_index"; return 0
        fi
    done <<< "$TORCH_INDEX_TABLE"
}

OS_NAME="$(uname -s)"
ARCH="$(uname -m)"

case "$OS_NAME" in
    Darwin)
        if [[ "$ARCH" == "arm64" ]]; then
            MINICONDA_URL="https://repo.anaconda.com/miniconda/Miniconda3-latest-MacOSX-arm64.sh"
        else
            MINICONDA_URL="https://repo.anaconda.com/miniconda/Miniconda3-latest-MacOSX-x86_64.sh"
        fi
        ;;
    Linux)
        case "$ARCH" in
            x86_64|amd64)  MINICONDA_URL="https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh" ;;
            aarch64|arm64) MINICONDA_URL="https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-aarch64.sh" ;;
            *)
                echo "Unsupported Linux architecture: $ARCH"
                exit 1
                ;;
        esac
        ;;
    MINGW*|MSYS*|CYGWIN*)
        echo "Windows detected. Please run this script in Git Bash or WSL."
        exit 1
        ;;
    *)
        echo "Unsupported operating system: $OS_NAME"
        exit 1
        ;;
esac

ACCELERATOR="$(detect_accelerator)"
COMPUTE_CAP=""
DRIVER_CUDA=""
TORCH_INDEX=""
echo "Detected: $OS_NAME $ARCH, accelerator: $ACCELERATOR"

# macOS keeps the conda PyTorch build it always had. On Linux PyTorch comes
# from PyTorch's own pip wheel index, chosen for this GPU.
CONDA_TORCH_SPEC=""
CONDA_TORCH_CHANNELS=""
if [[ "$OS_NAME" == "Darwin" ]]; then
    CONDA_TORCH_SPEC="pytorch=2.6.0"
    CONDA_TORCH_CHANNELS="-c pytorch"
fi

case "$ACCELERATOR" in
    cuda)
        COMPUTE_CAP="$(detect_compute_cap)"
        DRIVER_CUDA="$(detect_driver_cuda)"
        TORCH_INDEX="$(pick_torch_index "$COMPUTE_CAP" "$DRIVER_CUDA")"
        echo "GPU compute capability: ${COMPUTE_CAP:-unknown}, driver CUDA: ${DRIVER_CUDA:-unknown}"
        if [ -z "$TORCH_INDEX" ]; then
            echo "WARNING: no PyTorch CUDA build matches this driver (CUDA ${DRIVER_CUDA:-unknown})."
            echo "         Update the NVIDIA driver, or install torch by hand from"
            echo "         https://pytorch.org/get-started/locally/ and re-run."
            TORCH_INDEX="cpu"
        fi
        ;;
    rocm)
        echo "WARNING: an AMD GPU was detected. This installer only knows the CUDA"
        echo "         and CPU builds, so it will install the CPU one. Follow"
        echo "         https://pytorch.org/get-started/locally/ for a ROCm build,"
        echo "         then re-run this script."
        TORCH_INDEX="cpu"
        ;;
    cpu)
        if [[ "$OS_NAME" == "Linux" ]]; then
            echo "WARNING: no GPU detected. Fine-tuning needs one -- praisonai-train"
            echo "         llm refuses to run on CPU. The environment will still be"
            echo "         usable for dataset work and exports."
            TORCH_INDEX="cpu"
        fi
        ;;
esac

# Two pip steps:
#   1. torch + torchvision from the selected PyTorch index ONLY (--index-url):
#      with PyPI also in view, pip picks PyPI's newest torch, which may be built
#      for a newer CUDA than this driver runs.
#   2. Unsloth and its companions in ONE resolve, with torch/torchvision held
#      at what step 1 installed (a constraints file), so unsloth's own bounds
#      (trl, transformers, datasets upper limits) hold and torch cannot move.
# The floors equal the `llm` extra in pyproject.toml (a test keeps them equal).
PIP_PACKAGES=(
    "unsloth>=2026.12.5"
    "unsloth_zoo>=2026.12.4"
    "transformers>=4.52.4"
    "trl>=0.18.2"
    "peft>=0.18.0"
    "accelerate>=0.34.1"
    "bitsandbytes>=0.45.5,!=0.46.0,!=0.48.0"
    "datasets>=3.4.1"
    "sentencepiece>=0.2.0"
    "gguf>=0.10.0"
    "protobuf"
    "huggingface_hub>=0.34.0"
    "wandb"
    # The trainer itself: `praisonai-train llm` runs `python -m praisonai_train...`
    # inside this env. PRAISONAI_TRAIN_SPEC pins it (e.g. a local checkout path).
    "${PRAISONAI_TRAIN_SPEC:-praisonai-train}"
)
TORCH_PACKAGES=("torch>=2.6.0" "torchvision")
TORCH_INDEX_URL=""
if [ -n "$TORCH_INDEX" ]; then
    TORCH_INDEX_URL="https://download.pytorch.org/whl/$TORCH_INDEX"
fi
# Opt-in: a newer transformers than unsloth allows (new architectures such as
# qwen4_moe need >=5.26 while unsloth 2026.12.5 caps it at 5.17). "latest" or a
# version; installed with --no-deps after everything else.
TRANSFORMERS_OVERRIDE="${PRAISONAI_TRANSFORMERS:-}"

echo "Miniconda: $MINICONDA_URL"
echo "PyTorch wheel index: ${TORCH_INDEX:-conda (macOS)}"
[ -n "$TORCH_INDEX_URL" ] && echo "PyTorch packages: ${TORCH_PACKAGES[*]} (only from $TORCH_INDEX_URL)"
echo "Packages: ${PIP_PACKAGES[*]}"
if [ -n "$TRANSFORMERS_OVERRIDE" ]; then
    echo "transformers override: $TRANSFORMERS_OVERRIDE (--no-deps, outside unsloth's tested range)"
fi

if [ -n "$PRAISONAI_SETUP_DRY_RUN" ]; then
    echo "Dry run: nothing installed."
    exit 0
fi

# --- Side effects from here on ---------------------------------------------

if [[ "$OS_NAME" == "Linux" ]]; then
    # Install libcurl development package if not present (Debian based)
    if command -v dpkg &> /dev/null; then
        if ! dpkg -s libcurl4-openssl-dev &> /dev/null; then
            echo "libcurl4-openssl-dev is not installed. Installing..."
            sudo apt-get update
            sudo apt-get install -y libcurl4-openssl-dev
        else
            echo "libcurl4-openssl-dev is already installed."
        fi
    else
        echo "Non-Debian based Linux detected. Please ensure libcurl development libraries are installed."
    fi

    # Check if ollama is installed and executable; if not, install it
    if ! command -v ollama &> /dev/null; then
        echo "Ollama is not installed. Installing Ollama..."
        curl -fsSL https://ollama.com/install.sh | sh

        # Generate SSH key non-interactively only if it doesn't already exist
        if [ ! -f ~/.ssh/id_ed25519 ]; then
            echo "Generating SSH key for Ollama..."
            ssh-keygen -t ed25519 -N "" -f ~/.ssh/id_ed25519 -q
        else
            echo "SSH key ~/.ssh/id_ed25519 already exists. Skipping generation."
        fi
        echo "Copying SSH key to /usr/share/ollama/.ollama..."
        sudo cp ~/.ssh/id_ed25519 /usr/share/ollama/.ollama
    else
        echo "Ollama is already installed."
    fi
fi

# Check if conda is installed
if ! command -v conda &> /dev/null; then
    echo "Conda is not installed. Installing Miniconda..."
    wget "$MINICONDA_URL" -O ~/miniconda.sh
    bash ~/miniconda.sh -b -p "$HOME/miniconda"
    source "$HOME/miniconda/bin/activate"
    conda init
else
    echo "Conda is already installed."
fi

# Create and activate the Conda environment
ENV_NAME="praison_env"
if conda info --envs | grep -q "$ENV_NAME"; then
    echo "Environment $ENV_NAME already exists. Recreating..."
    conda env remove -y -n "$ENV_NAME"
fi
echo "Creating environment $ENV_NAME..."
conda create --name "$ENV_NAME" python=3.11 $CONDA_TORCH_SPEC $CONDA_TORCH_CHANNELS -y

# Activate the environment
source "$HOME/miniconda/bin/activate" "$ENV_NAME"

# Install cmake via conda
echo "Installing cmake..."
conda install -y cmake

# Get full path of pip within the activated environment
PIP_FULL_PATH=$(conda run -n "$ENV_NAME" which pip)

$PIP_FULL_PATH install --upgrade pip
CONSTRAINT_ARGS=()
if [ -n "$TORCH_INDEX_URL" ]; then
    $PIP_FULL_PATH install --index-url "$TORCH_INDEX_URL" "${TORCH_PACKAGES[@]}"
    TORCH_VER="$($PIP_FULL_PATH show torch 2>/dev/null | sed -n 's/^Version: //p')"
    VISION_VER="$($PIP_FULL_PATH show torchvision 2>/dev/null | sed -n 's/^Version: //p')"
    if [ -z "$TORCH_VER" ] || [ -z "$VISION_VER" ]; then
        echo "ERROR: torch/torchvision did not install from $TORCH_INDEX_URL." >&2
        exit 1
    fi
    CONSTRAINTS="$(mktemp)"
    printf 'torch==%s\ntorchvision==%s\n' "$TORCH_VER" "$VISION_VER" > "$CONSTRAINTS"
    CONSTRAINT_ARGS=(-c "$CONSTRAINTS")
    echo "torch $TORCH_VER, torchvision $VISION_VER held for the next step."
fi
$PIP_FULL_PATH install "${CONSTRAINT_ARGS[@]}" "${PIP_PACKAGES[@]}"
if [ -n "$TRANSFORMERS_OVERRIDE" ]; then
    if [ "$TRANSFORMERS_OVERRIDE" = "latest" ]; then
        $PIP_FULL_PATH install -U --no-deps transformers
    else
        $PIP_FULL_PATH install --no-deps "transformers==$TRANSFORMERS_OVERRIDE"
    fi
fi

echo "Setup completed successfully!"
