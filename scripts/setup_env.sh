#!/usr/bin/env bash
set -euo pipefail

# ============================================================
# CUDA Project Environment
# Independent CUDA GEMM Optimization
# ============================================================

CUDA_PKG="cuda-toolkit-13-0"
CUDA_VERSION="13.0.3-1"

NCU_PKG="nsight-compute-2025.2.0"
NCU_VERSION="2025.2.0.11-1"

NUMPY_VERSION="1.26.4"

CUDA_HOME="/usr/local/cuda-13.0"
NCU_DIR="/opt/nvidia/nsight-compute/2025.2.0"

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

APT_PROTECTION_FILE="/etc/apt/apt.conf.d/99cuda-driver-protection"

INSTALL_NCU=0
PAUSE_AUTO_UPDATES=0
PROTECT_ONLY=0

RESTORE_TIMERS=()

# ============================================================
# 0. Common functions and arguments
# ============================================================

section()
{
    printf '\n============================================================\n'
    printf '%s\n' "$1"
    printf '============================================================\n'
}

fail()
{
    echo "ERROR: $*" >&2
    exit 1
}

for arg in "$@"; do
    case "${arg}" in
        --with-ncu)
            INSTALL_NCU=1
            ;;
        --pause-auto-updates)
            PAUSE_AUTO_UPDATES=1
            ;;
        --protect-only)
            PROTECT_ONLY=1
            ;;
        *)
            fail "Unknown argument: ${arg}"
            ;;
    esac
done

trap 'echo "ERROR: Setup failed at line ${LINENO}." >&2' ERR

if [[ "${EUID}" -ne 0 ]]; then
    fail "Run this script as root."
fi

TEMP_DIR="$(mktemp -d)"

cleanup()
{
    local status=$?

    rm -rf "${TEMP_DIR}" || true

    if [[ "${PAUSE_AUTO_UPDATES}" -eq 0 ]]; then
        for timer in "${RESTORE_TIMERS[@]}"; do
            if ! systemctl start "${timer}"; then
                echo "WARNING: Failed to restart ${timer}." >&2
                status=1
            fi
        done
    fi

    return "${status}"
}

trap cleanup EXIT

# Prevent accidental NVIDIA driver replacement.
safe_install()
{
    local plan

    plan="$(apt-get -s install "$@")"

    if grep -Eq \
        '^(Inst|Remv) (cuda-drivers|cuda-compat-|nvidia-|libnvidia-|linux-modules-nvidia-|linux-objects-nvidia-|linux-signatures-nvidia-|xserver-xorg-video-nvidia)' \
        <<< "${plan}"; then

        echo "${plan}"
        fail "APT would modify NVIDIA driver packages."
    fi

    apt-get install -y --no-remove "$@"
}

package_installed()
{
    [[ "$(dpkg-query -W -f='${Status}' "$1" 2>/dev/null || true)" \
        == "install ok installed" ]]
}

check_package_version()
{
    local pkg="$1"
    local expected="$2"
    local installed

    if package_installed "${pkg}"; then
        installed="$(dpkg-query -W -f='${Version}' "${pkg}")"

        if [[ "${installed}" != "${expected}" ]]; then
            fail "${pkg}: installed ${installed}, expected ${expected}."
        fi
    fi
}

package_available()
{
    apt-cache madison "$1" | awk -v version="$2" '
        $3 == version { found = 1 }
        END { exit !found }
    '
}

check_apt_status()
{
    local state
    local audit

    for service in apt-daily.service apt-daily-upgrade.service; do

        state="$(systemctl show \
            --property=ActiveState \
            --value "${service}")"

        if [[ "${state}" != "inactive" ]]; then

            systemctl status "${service}" --no-pager || true

            fail "${service} is ${state}. Resolve it before setup."
        fi
    done

    if command -v fuser >/dev/null 2>&1; then

        if fuser \
            /var/lib/dpkg/lock-frontend \
            /var/lib/dpkg/lock \
            /var/lib/apt/lists/lock \
            /var/cache/apt/archives/lock \
            >/dev/null 2>&1; then

            fail "APT or dpkg is currently busy."
        fi
    fi

    audit="$(dpkg --audit)"

    if [[ -n "${audit}" ]]; then
        echo "${audit}"
        fail "Unfinished package configuration detected."
    fi
}

check_driver_consistency()
{
    local loaded_driver
    local installed_driver

    if [[ -r /proc/driver/nvidia/version ]]; then

        loaded_driver="$(awk 'NR == 1 {
            for (i = 1; i <= NF; ++i) {
                if ($i ~ /^[0-9]+\.[0-9]+\.[0-9]+$/) {
                    print $i
                    exit
                }
            }
        }' /proc/driver/nvidia/version)"

        installed_driver="$(modinfo -F version nvidia 2>/dev/null || true)"

        echo "Loaded NVIDIA driver: ${loaded_driver}"
        echo "Installed NVIDIA driver: ${installed_driver}"

        if [[ -n "${loaded_driver}" &&
              -n "${installed_driver}" &&
              "${loaded_driver}" != "${installed_driver}" ]]; then

            fail "NVIDIA driver mismatch. Reboot the instance first."
        fi
    fi

    nvidia-smi -L ||
        fail "NVIDIA GPU initialization failed."
}

# ============================================================
# 1. Check system and protect automatic updates
# ============================================================

section "[1/5] Checking system and automatic updates"

source /etc/os-release

if [[ "${ID}" != "ubuntu" ||
      "${VERSION_ID}" != "22.04" && "${VERSION_ID}" != "24.04" ]]; then

    fail "Ubuntu 22.04 or 24.04 is required."
fi

if [[ "$(uname -m)" != "x86_64" ]]; then
    fail "x86_64 architecture is required."
fi

command -v systemctl >/dev/null 2>&1 ||
    fail "systemctl is unavailable."

if [[ ! -d /run/systemd/system ]]; then
    fail "This script requires a systemd-based Ubuntu VM."
fi

# Protect NVIDIA driver packages from unattended upgrades.
cat > "${APT_PROTECTION_FILE}" <<'APT_EOF'
Unattended-Upgrade::Package-Blacklist {
    "^nvidia-";
    "^libnvidia-";
    "^cuda-drivers";
    "^cuda-compat-";
    "^linux-modules-nvidia-";
    "^linux-objects-nvidia-";
    "^linux-signatures-nvidia-";
    "^xserver-xorg-video-nvidia-";
};
APT_EOF

chmod 644 "${APT_PROTECTION_FILE}"

echo "NVIDIA driver automatic update protection enabled."

# Stop timers before package installation.
# Restore previously active timers unless explicitly disabled.
if [[ "${PAUSE_AUTO_UPDATES}" -eq 1 ]]; then

    systemctl disable --now \
        apt-daily.timer \
        apt-daily-upgrade.timer

    echo "WARNING: Automatic system updates paused."
    echo "Manual APT updates remain available."

else

    for timer in apt-daily.timer apt-daily-upgrade.timer; do

        if systemctl is-active --quiet "${timer}"; then

            RESTORE_TIMERS+=("${timer}")

            systemctl stop "${timer}"
        fi
    done

    echo "Automatic update timers paused during setup."
fi

# Never interrupt an active package installation.
check_apt_status

if [[ "${PROTECT_ONLY}" -eq 1 ]]; then

    echo "PASS: Automatic update protection configured."

    exit 0
fi

# Check NVIDIA driver.
command -v nvidia-smi >/dev/null 2>&1 ||
    fail "nvidia-smi is unavailable."

check_driver_consistency

GPU_NAME="$(nvidia-smi --query-gpu=name \
    --format=csv,noheader | sed -n '1p')"

DRIVER_VERSION="$(nvidia-smi --query-gpu=driver_version \
    --format=csv,noheader | sed -n '1p')"

echo "GPU: ${GPU_NAME}"
echo "Driver: ${DRIVER_VERSION}"

if [[ "${GPU_NAME}" != *"RTX 5050"* &&
      "${GPU_NAME}" != *"RTX 5060"* &&
      "${GPU_NAME}" != *"RTX 5070"* &&
      "${GPU_NAME}" != *"RTX 5080"* &&
      "${GPU_NAME}" != *"RTX 5090"* ]]; then

    fail "This environment requires GeForce RTX 50 series."
fi

if [[ "${DRIVER_VERSION%%.*}" -lt 580 ]]; then
    fail "CUDA 13.x requires NVIDIA driver 580 or newer."
fi

check_package_version "${CUDA_PKG}" "${CUDA_VERSION}"

if [[ "${INSTALL_NCU}" -eq 1 ]]; then
    check_package_version "${NCU_PKG}" "${NCU_VERSION}"
fi

# ============================================================
# 2. Install basic development tools
# ============================================================

section "[2/5] Installing development tools"

export DEBIAN_FRONTEND=noninteractive

apt-get update

safe_install \
    build-essential \
    make \
    cmake \
    ninja-build \
    git \
    wget \
    ca-certificates \
    psmisc \
    python3 \
    python3-dev \
    python3-pip \
    python3-venv

gcc --version
g++ --version
python3 --version
ninja --version

# ============================================================
# 3. Install CUDA Toolkit and optional Nsight Compute
# ============================================================

section "[3/5] Installing CUDA Toolkit"

NEED_REPO=0

if ! package_installed "${CUDA_PKG}"; then

    if ! package_available "${CUDA_PKG}" "${CUDA_VERSION}"; then
        NEED_REPO=1
    fi
fi

if [[ "${INSTALL_NCU}" -eq 1 ]]; then

    if ! package_installed "${NCU_PKG}"; then

        if ! package_available "${NCU_PKG}" "${NCU_VERSION}"; then
            NEED_REPO=1
        fi
    fi
fi

if [[ "${NEED_REPO}" -eq 1 ]]; then

    DISTRO="ubuntu${VERSION_ID//./}"
    KEYRING="${TEMP_DIR}/cuda-keyring.deb"

    wget -q -O "${KEYRING}" \
        "https://developer.download.nvidia.com/compute/cuda/repos/${DISTRO}/x86_64/cuda-keyring_1.1-1_all.deb"

    dpkg -i "${KEYRING}"

    apt-get update
fi

if ! package_installed "${CUDA_PKG}"; then

    package_available "${CUDA_PKG}" "${CUDA_VERSION}" ||
        fail "Pinned CUDA Toolkit package is unavailable."

    safe_install "${CUDA_PKG}=${CUDA_VERSION}"

else

    echo "CUDA Toolkit is already installed."
fi

check_package_version "${CUDA_PKG}" "${CUDA_VERSION}"

if [[ "${INSTALL_NCU}" -eq 1 ]]; then

    if ! package_installed "${NCU_PKG}"; then

        package_available "${NCU_PKG}" "${NCU_VERSION}" ||
            fail "Pinned Nsight Compute package is unavailable."

        safe_install "${NCU_PKG}=${NCU_VERSION}"

    else

        echo "Nsight Compute is already installed."
    fi

    check_package_version "${NCU_PKG}" "${NCU_VERSION}"

else

    echo "Dedicated Nsight Compute installation skipped."
fi

# ============================================================
# 4. Configure CUDA environment
# ============================================================

section "[4/5] Configuring CUDA environment"

ENV_FILE="/etc/profile.d/cuda-gemm-env.sh"
BASHRC_LINE="source ${ENV_FILE}"

cat > "${ENV_FILE}" <<'ENV_EOF'
export CUDA_HOME=/usr/local/cuda-13.0

case ":${PATH}:" in
    *":${CUDA_HOME}/bin:"*) ;;
    *) export PATH="${CUDA_HOME}/bin:${PATH}" ;;
esac

if [ -x /opt/nvidia/nsight-compute/2025.2.0/ncu ]; then

    case ":${PATH}:" in
        *":/opt/nvidia/nsight-compute/2025.2.0:"*) ;;
        *) export PATH="/opt/nvidia/nsight-compute/2025.2.0:${PATH}" ;;
    esac
fi
ENV_EOF

chmod 644 "${ENV_FILE}"

touch /root/.bashrc

if ! grep -Fxq "${BASHRC_LINE}" /root/.bashrc; then

    printf '\n%s\n' "${BASHRC_LINE}" >> /root/.bashrc
fi

source "${ENV_FILE}"

hash -r

NVCC_PATH="$(command -v nvcc || true)"

if [[ "${NVCC_PATH}" != "${CUDA_HOME}/bin/nvcc" ]]; then
    fail "nvcc resolved to an unexpected path."
fi

NVCC_VERSION="$(nvcc --version)"

echo "${NVCC_VERSION}"

if [[ "${NVCC_VERSION}" != *"release 13.0"* ]]; then
    fail "CUDA Toolkit version mismatch."
fi

echo "CUDA_HOME: ${CUDA_HOME}"
echo "nvcc path: ${NVCC_PATH}"

# ============================================================
# 5. Create Python virtual environment
# ============================================================


section "[5/5] Installing GEMM analysis dependencies"

VENV_DIR="${ROOT_DIR}/.venv"

if [[ ! -x "${VENV_DIR}/bin/python" ]]; then
    python3 -m venv "${VENV_DIR}"
fi

"${VENV_DIR}/bin/python" -m pip install \
    numpy==1.26.4 \
    matplotlib==3.10.7

"${VENV_DIR}/bin/python" -m pip check

section "Environment verification"

nvidia-smi
nvcc --version

if [[ "${INSTALL_NCU}" -eq 1 ]]; then
    ncu --version
fi

echo "Project root: ${ROOT_DIR}"
echo "Python venv: ${VENV_DIR}"

echo "[PASS] GEMM environment ready"
