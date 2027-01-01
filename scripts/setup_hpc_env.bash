#!/bin/bash
# Installs everything the pipeline needs into $MITO_TOOLS_DIR (see mito_env.bash). What is already there stays. Downloads about 1 GB, so
# run it on a compute node:
#
#   srun -A <account> -N1 -c4 --mem=16G -t 01:00:00 bash scripts/setup_hpc_env.bash
#
#   envs/mito4d_env      Python with the packages below
#   bftools              Bio-Formats, which reads SlideBook files
#   readers              3i's own SlideBook reader for Bio-Formats
#   ilastik              finds the mitochondria (Stage 4)
#   jre                  Java, only if the system has none
#   activate_mito4d.sh   loads all of this; the jobs use it
#   env_freeze.txt, install_manifest.txt    the exact versions
set -euo pipefail

# ------------------------------------------------------------------ versions
PYTHON_MODULES=(python/3.12.7 uv/0.13.1)
PACKAGES=(numpy==2.0.2 scipy==1.18.1 pandas==3.1.1 tifffile==2026.4.11 imagecodecs==2026.3.6 pillow==13.0.0 opencv-python-headless==5.1.0.95 scikit-image==0.26.0 scikit-fmm==2025.6.23)
BFTOOLS_VERSION="8.5.0"
ILASTIK_VERSION="1.4.2"         # must be the version that the classifier was trained with
# The newer reader of 2026-09-03 does not load on Linux. Bio-Formats then uses its own reader, which fails on SlideBook 6 files
SLIDEBOOK_READER_URL="https://sites.imagej.net/SlideBook/jars/bio-formats/SlideBook6Reader.jar-20250730183505"
JAVA_URL="https://api.adoptium.net/v3/binary/latest/17/ga/linux/x64/jre/hotspot/normal/eclipse"
# ---------------------------------------------------------------------------

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "${REPO}/scripts/mito_env.bash"
TOOLS="${MITO_TOOLS_DIR}"
ENV="${TOOLS}/envs/mito4d_env"
READER="${TOOLS}/readers/SlideBook6Reader.jar"
ILASTIK="${TOOLS}/ilastik-${ILASTIK_VERSION}-Linux"

stop() { echo "[ERROR] $*" >&2; exit 1; }
download() { echo "downloading ${1##*/}"; curl -LfsS "$1" -o "$2"; }       # follows redirects, stops at errors

[[ "$(hostname -s)" != dev* ]] || stop "too heavy for the login server: use srun, as described at the top of this script"
mkdir -p "${TOOLS}/envs" "${TOOLS}/readers" "${MITO_SCRATCH_ROOT}/tmp"
DOWNLOADS="$(mktemp -d "${MITO_SCRATCH_ROOT}/tmp/setup_XXXXXX")"           # /tmp on the nodes is too small
trap 'rm -rf "${DOWNLOADS}"' EXIT
export UV_CACHE_DIR="${DOWNLOADS}/uv_cache" UV_LINK_MODE=copy

command -v module >/dev/null 2>&1 || source /usr/share/Modules/init/bash
set +u      # the modules use variables that may not be set
module load "${PYTHON_MODULES[@]}"
set -u

echo "== Python"
[[ -x "${ENV}/bin/python" ]] || uv venv "${ENV}" --python "$(command -v python3)"
uv pip install --python "${ENV}/bin/python" "${PACKAGES[@]}"
uv pip freeze --python "${ENV}/bin/python" > "${TOOLS}/env_freeze.txt"

echo "== Java"
if command -v java >/dev/null 2>&1; then
    JAVA="$(dirname "$(dirname "$(readlink -f "$(command -v java)")")")"
else
    JAVA="${TOOLS}/jre"
    if [[ ! -x "${JAVA}/bin/java" ]]; then
        download "${JAVA_URL}" "${DOWNLOADS}/java.tar.gz"
        mkdir -p "${JAVA}"
        tar -xzf "${DOWNLOADS}/java.tar.gz" -C "${JAVA}" --strip-components=1      # without the folder that has the version in its name
    fi
fi
export JAVA_HOME="${JAVA}" PATH="${JAVA}/bin:${PATH}"

echo "== Bio-Formats and the SlideBook reader"
[[ -f "${READER}" ]] || download "${SLIDEBOOK_READER_URL}" "${READER}"
if ! "${TOOLS}/bftools/showinf" -version 2>/dev/null | grep -qF "${BFTOOLS_VERSION}"; then
    download "https://downloads.openmicroscopy.org/bio-formats/${BFTOOLS_VERSION}/artifacts/bftools.zip" "${DOWNLOADS}/bftools.zip"
    unzip -q "${DOWNLOADS}/bftools.zip" -d "${DOWNLOADS}"
    [[ ! -d "${TOOLS}/bftools" ]] || mv "${TOOLS}/bftools" "${TOOLS}/bftools_before_$(date +%F_%H%M%S)"
    mv "${DOWNLOADS}/bftools" "${TOOLS}/bftools"
fi
"${TOOLS}/bftools/showinf" -version | grep -qF "${BFTOOLS_VERSION}" || stop "Bio-Formats ${BFTOOLS_VERSION} does not run"
# If the reader cannot load its library, Bio-Formats says nothing and uses its own reader
unzip -q -o "${READER}" 'META-INF/lib/linux_64/libSBReadFile.so' -d "${DOWNLOADS}/reader"
"${ENV}/bin/python" -c 'import ctypes, sys; ctypes.CDLL(sys.argv[1])' "${DOWNLOADS}/reader/META-INF/lib/linux_64/libSBReadFile.so" \
    || stop "this SlideBook reader does not load here: choose another build at https://sites.imagej.net/SlideBook/jars/bio-formats/"

echo "== ilastik"
if [[ ! -x "${ILASTIK}/run_ilastik.sh" ]]; then
    download "https://files.ilastik.org/ilastik-${ILASTIK_VERSION}-Linux.tar.bz2" "${DOWNLOADS}/ilastik.tar.bz2"
    tar -xjf "${DOWNLOADS}/ilastik.tar.bz2" -C "${TOOLS}"
fi
ln -sfn "${ILASTIK}" "${TOOLS}/ilastik"

echo "== the file that loads everything"
cat > "${TOOLS}/activate_mito4d.sh" <<EOF
#!/bin/bash
# Written by setup_hpc_env.bash. For jobs:  source ${TOOLS}/activate_mito4d.sh
command -v module >/dev/null 2>&1 || source /usr/share/Modules/init/bash
module load ${PYTHON_MODULES[0]} 2>/dev/null || true
source "${ENV}/bin/activate"
export MITO_TOOLS_DIR="${TOOLS}"
source "\${MITO_REPO_DIR:-${REPO}}/scripts/mito_env.bash"
# Not every node has the same Java
if [[ -x "${JAVA}/bin/java" ]]; then export JAVA_HOME="${JAVA}"; else export JAVA_HOME="\$(dirname "\$(dirname "\$(readlink -f "\$(command -v java)")")")"; fi
export BF_JAVA_HOME="\${JAVA_HOME}" BF_CP="${READER}" PATH="\${JAVA_HOME}/bin:${TOOLS}/bftools:\${PATH}"
EOF

{
    echo "installed=$(date -u --iso-8601=seconds) on $(hostname)"
    echo "python=$("${ENV}/bin/python" --version)"
    echo "java=$(java -version 2>&1 | head -1)"
    echo "bftools=${BFTOOLS_VERSION}"
    echo "slidebook_reader_sha256=$(sha256sum "${READER}" | cut -d' ' -f1)"
    echo "ilastik=${ILASTIK_VERSION}"
} | tee "${TOOLS}/install_manifest.txt"
echo "done. Load it with: source ${TOOLS}/activate_mito4d.sh"
