#!/usr/bin/env bash
# Prepare a machine (this computer or a GPU server) for IAC Studio.
#
#   scripts/setup_host.sh [options]
#
# What it does (after showing the plan and asking for confirmation):
#   1. finds conda / mamba (offers to install Miniforge into ~/miniforge3 if none is found),
#   2. creates the environment "iacstudio" (Python 3.12) with PyTorch for the CUDA version of the driver and the
#      iacstudio package from --source, pinned by environments/iacstudio-constraints.txt,
#   3. with --with-tf: creates the environment "iac-tf" from environments/iac-tf.yml (TensorFlow backend; the
#      reference code is bundled with iacstudio, nothing is cloned),
#   4. writes the site configuration ($IACSTUDIO_CONFIG_HOME or ~/.config/iacstudio/site.yaml) with the
#      interpreter paths, so that study files only need the dataset location and the output folder,
#   5. runs "iacstudio doctor" (and "iacstudio doctor --tf").
# Nothing outside the conda environments and the site configuration is changed; no sudo.
#
# Options
#   --source PATH|URL   iacstudio source (checkout, sdist/wheel or pip URL); default: the checkout containing this script
#   --gui               also install the desktop application (PySide6, pyqtgraph)
#   --with-tf           also set up the TensorFlow backend
#   --tf-repo DIR       use an existing checkout of the reference code instead of the bundled copy (run as is,
#                       without the corrections listed in src/iacstudio/tf_reference/UPSTREAM.md)
#   --torch auto|cpu|cu126|cu130   PyTorch build (default: auto, from nvidia-smi)
#   --env NAME / --tf-env NAME     environment names (default: iacstudio / iac-tf)
#   --env-root DIR      create the environments under DIR instead of the conda default location
#   --recreate          remove and recreate existing environments
#   --temp-cache        download into a temporary pip / conda package cache that is deleted at the end (saves disk
#                       space and leaves the shared caches of the user untouched)
#   --yes               do not ask for confirmation
#   --dry-run           only print the plan
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
SOURCE="" GUI=0 WITH_TF=0 TF_REPO=""
TORCH="auto" ENV_NAME="iacstudio" TF_ENV_NAME="iac-tf" ENV_ROOT="" RECREATE=0 YES=0 DRY=0 TEMP_CACHE=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --source) SOURCE="$2"; shift 2 ;;
    --gui) GUI=1; shift ;;
    --with-tf) WITH_TF=1; shift ;;
    --tf-repo) TF_REPO="$2"; shift 2 ;;
    --torch) TORCH="$2"; shift 2 ;;
    --env) ENV_NAME="$2"; shift 2 ;;
    --tf-env) TF_ENV_NAME="$2"; shift 2 ;;
    --env-root) ENV_ROOT="$2"; shift 2 ;;
    --recreate) RECREATE=1; shift ;;
    --temp-cache) TEMP_CACHE=1; shift ;;
    --yes|-y) YES=1; shift ;;
    --dry-run) DRY=1; shift ;;
    -h|--help) sed -n "2,32p" "$0"; exit 0 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
done
[[ -z "$SOURCE" ]] && SOURCE="$ROOT"
TF_REPO="${TF_REPO/#\~/$HOME}"
[[ -n "$TF_REPO" && ! -d "$TF_REPO/src/cnn" ]] && { echo "--tf-repo: no reference code (src/cnn) in $TF_REPO" >&2; exit 2; }
CONSTRAINTS="$ROOT/environments/iacstudio-constraints.txt"
TF_YML="$ROOT/environments/iac-tf.yml"
CONFIG_HOME="${IACSTUDIO_CONFIG_HOME:-${XDG_CONFIG_HOME:-$HOME/.config}/iacstudio}"

say() { printf '==> %s\n' "$*"; }
warn() { printf 'WARNING: %s\n' "$*" >&2; }
die() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }

[[ "$(uname -s)" == "Linux" ]] || die "IAC Studio supports Linux execution hosts"
[[ -f "$CONSTRAINTS" ]] || die "missing $CONSTRAINTS (run the script from an iacstudio checkout)"

# ---------------------------------------------------------------------------------------------- conda
CONDA=""
for c in "${CONDA_EXE:-}" "$(command -v mamba 2>/dev/null || true)" "$(command -v conda 2>/dev/null || true)" \
         "$HOME/miniforge3/bin/conda" "$HOME/mambaforge/bin/conda" "$HOME/miniconda3/bin/conda" "$HOME/anaconda3/bin/conda"; do
  if [[ -n "$c" && -x "$c" ]]; then CONDA="$c"; break; fi
done
INSTALL_MINIFORGE=0
if [[ -z "$CONDA" ]]; then
  INSTALL_MINIFORGE=1
  CONDA="$HOME/miniforge3/bin/conda"
fi

env_prefix() {  # path of an environment
  if [[ -n "$ENV_ROOT" ]]; then echo "$ENV_ROOT/$1"; else
    local base; base="$("$CONDA" info --base 2>/dev/null || echo "$HOME/miniforge3")"; echo "$base/envs/$1"; fi
}

# ---------------------------------------------------------------------------------------------- GPU / torch build
DRIVER_CUDA=""
if command -v nvidia-smi >/dev/null 2>&1; then
  DRIVER_CUDA="$(nvidia-smi 2>/dev/null | sed -n 's/.*CUDA Version: *\([0-9.]*\).*/\1/p' | head -1)"
  GPU_NAME="$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | head -1)"
fi
if [[ "$TORCH" == "auto" ]]; then
  if [[ -z "$DRIVER_CUDA" ]]; then TORCH="cpu"
  else
    major="${DRIVER_CUDA%%.*}"; minor="${DRIVER_CUDA#*.}"; minor="${minor%%.*}"
    if (( major >= 13 )); then TORCH="cu130"
    elif (( major == 12 && minor >= 6 )); then TORCH="cu126"
    else TORCH="cpu"; warn "driver CUDA $DRIVER_CUDA is older than 12.6; installing the CPU build of PyTorch (update the driver for GPU support)"
    fi
  fi
fi
TORCH_INDEX="https://download.pytorch.org/whl/$TORCH"
TF_PKG="tensorflow[and-cuda]==2.17.0"; [[ -z "$DRIVER_CUDA" ]] && TF_PKG="tensorflow-cpu==2.17.0"

EXTRAS="smp,nnunetv2"; [[ $GUI -eq 1 ]] && EXTRAS="all"
PY_ENV="$(env_prefix "$ENV_NAME")"
TF_ENV="$(env_prefix "$TF_ENV_NAME")"

# ---------------------------------------------------------------------------------------------- plan
echo
echo "IAC Studio host setup on $(hostname)"
echo "  GPU                 : ${GPU_NAME:-none detected} ${DRIVER_CUDA:+(driver CUDA $DRIVER_CUDA)}"
echo "  conda               : $CONDA$([[ $INSTALL_MINIFORGE -eq 1 ]] && echo '  (not found: Miniforge will be installed into ~/miniforge3)')"
echo "  environment         : $PY_ENV  (Python 3.12, PyTorch $TORCH, iacstudio[$EXTRAS] from $SOURCE)"
echo "  pinned versions     : $CONSTRAINTS"
if [[ $WITH_TF -eq 1 ]]; then
  echo "  TensorFlow backend  : $TF_ENV  (from $TF_YML, $TF_PKG)"
  echo "  reference code      : ${TF_REPO:-bundled with iacstudio (src/iacstudio/tf_reference)}"
fi
echo "  site configuration  : $CONFIG_HOME/site.yaml"
[[ $TEMP_CACHE -eq 1 ]] && echo "  download cache      : temporary (deleted at the end)"
[[ "${IACSTUDIO_KEEP_PIP_CONFIG:-0}" != "1" ]] && echo "  pip configuration   : ignored (public indexes only; IACSTUDIO_KEEP_PIP_CONFIG=1 keeps it)"
echo "  download size       : about 3-5 GB (PyTorch, CUDA libraries$([[ $WITH_TF -eq 1 ]] && echo ', TensorFlow'))"
[[ $RECREATE -eq 1 ]] && echo "  existing environments with these names will be REMOVED and recreated"
echo
if [[ $DRY -eq 1 ]]; then echo "(dry run: nothing changed)"; exit 0; fi
if [[ $YES -ne 1 ]]; then
  read -r -p "Proceed? [y/N] " ans
  [[ "$ans" =~ ^[Yy]$ ]] || { echo "aborted"; exit 1; }
fi

# Reproducible installs: ignore personal / global pip configuration files (extra indexes, mirrors) unless
# IACSTUDIO_KEEP_PIP_CONFIG=1 (e.g. when a proxy or an internal mirror is required).
if [[ "${IACSTUDIO_KEEP_PIP_CONFIG:-0}" != "1" ]]; then export PIP_CONFIG_FILE=/dev/null; fi

if [[ $TEMP_CACHE -eq 1 ]]; then
  CACHE_DIR="$(mktemp -d "${TMPDIR:-/tmp}/iacstudio-setup-cache.XXXXXX")"
  export PIP_CACHE_DIR="$CACHE_DIR/pip" CONDA_PKGS_DIRS="$CACHE_DIR/conda"
  trap 'rm -rf "$CACHE_DIR"' EXIT
fi

# ---------------------------------------------------------------------------------------------- 1. conda
if [[ $INSTALL_MINIFORGE -eq 1 ]]; then
  say "installing Miniforge into ~/miniforge3"
  tmp="$(mktemp -d)"
  curl -fsSL -o "$tmp/miniforge.sh" "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-$(uname -m).sh"
  bash "$tmp/miniforge.sh" -b -p "$HOME/miniforge3"
  rm -rf "$tmp"
fi

create_env() {  # name prefix python
  local prefix="$2"
  if [[ -d "$prefix" && $RECREATE -eq 1 ]]; then say "removing $prefix"; "$CONDA" env remove -y -p "$prefix" >/dev/null; fi
  if [[ ! -x "$prefix/bin/python" ]]; then
    say "creating environment $prefix"
    "$CONDA" create -y -q -p "$prefix" -c conda-forge "python=$3" pip >/dev/null
  else
    say "reusing environment $prefix"
  fi
}

# ---------------------------------------------------------------------------------------------- 2. iacstudio env
create_env "$ENV_NAME" "$PY_ENV" 3.12
PY="$PY_ENV/bin/python"
say "installing PyTorch ($TORCH)"
"$PY" -m pip install -q --upgrade pip
"$PY" -m pip install -q -c "$CONSTRAINTS" torch torchvision --index-url "$TORCH_INDEX" \
  || { warn "the pinned PyTorch version is not available for $TORCH; installing the newest one"
       "$PY" -m pip install -q torch torchvision --index-url "$TORCH_INDEX"; }
say "installing iacstudio[$EXTRAS] from $SOURCE"
if [[ -d "$SOURCE" ]]; then
  "$PY" -m pip install -q -c "$CONSTRAINTS" "$SOURCE[$EXTRAS]"
else
  "$PY" -m pip install -q -c "$CONSTRAINTS" "iacstudio[$EXTRAS] @ $SOURCE" 2>/dev/null || "$PY" -m pip install -q -c "$CONSTRAINTS" "$SOURCE"
fi

# torchvision must come from the same index as torch (a PyPI wheel pulled in by a dependency would not match)
if ! "$PY" -c "import torch, torchvision.ops" >/dev/null 2>&1; then
  say "reinstalling torchvision from the PyTorch index ($TORCH)"
  "$PY" -m pip install -q --force-reinstall --no-deps -c "$CONSTRAINTS" torchvision --index-url "$TORCH_INDEX"
fi

# ---------------------------------------------------------------------------------------------- 3. TensorFlow backend
TF_PY=""
if [[ $WITH_TF -eq 1 ]]; then
  if [[ -d "$TF_ENV" && $RECREATE -eq 1 ]]; then say "removing $TF_ENV"; "$CONDA" env remove -y -p "$TF_ENV" >/dev/null; fi
  if [[ ! -x "$TF_ENV/bin/python" ]]; then
    say "creating environment $TF_ENV"
    yml="$(mktemp --suffix=.yml)"
    sed "s|tensorflow\[and-cuda\]==2.17.0|$TF_PKG|" "$TF_YML" > "$yml"
    "$CONDA" env create -q -p "$TF_ENV" -f "$yml" >/dev/null
    rm -f "$yml"
  else
    say "reusing environment $TF_ENV"
  fi
  TF_PY="$TF_ENV/bin/python"
fi

# ---------------------------------------------------------------------------------------------- 4. site configuration
mkdir -p "$CONFIG_HOME"
{
  echo "# written by scripts/setup_host.sh on $(date -Iseconds); defaults for study files on this host"
  echo "python: $PY"
  if [[ -n "$TF_PY" ]]; then
    echo "tensorflow:"
    echo "  python: $TF_PY"
    [[ -n "$TF_REPO" ]] && echo "  repo: $TF_REPO"
  fi
} > "$CONFIG_HOME/site.yaml"
say "wrote $CONFIG_HOME/site.yaml"

# ---------------------------------------------------------------------------------------------- 5. checks
CHECKS=0
say "iacstudio doctor"
"$PY" -m iacstudio doctor || { warn "doctor reported a problem"; CHECKS=1; }
if [[ -n "$TF_PY" ]]; then
  say "iacstudio doctor --tf"
  "$PY" -m iacstudio doctor --tf || { warn "the TensorFlow backend check reported a problem"; CHECKS=1; }
fi
echo
echo "IACSTUDIO_PYTHON=$PY"
[[ -n "$TF_PY" ]] && echo "IACSTUDIO_TF_PYTHON=$TF_PY"
if [[ $CHECKS -ne 0 ]]; then
  echo "Installed, but the checks above failed: fix the reported problem and run the script again (environments are reused)."
  exit 3
fi
echo "Done. Study files on this host only need dataset.root and output_dir (and the execution host profile in the GUI)."
