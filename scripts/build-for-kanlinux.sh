#!/usr/bin/env bash
#
# build & install ggml-vulkan x86-64 (llama.cpp) into the running Kan-Linux system
#
# Builds llama.cpp and deploys it into the running OS (/usr/bin + /usr/lib),
# so a system that expects an OS built-in llama.cpp can be exercised without
# reinstalling the OS image. Self-contained: needs only this tree and the
# running system's own Vulkan install.
#
# Build directory: out/ggmlvulkan-kanlinux (kept apart from
# out/ggmlvulkan-x86-linux so build-run-ggmlvulkan-x86-linux.sh testing is
# not disturbed).
#
# Build-time / OS split for Vulkan:
#   - headers and the link library come from the running OS
#     (/usr/include, /usr/lib/libvulkan.so)
#   - glslc (shader compiler) is the executable from this tree's
#     prebuilts/Vulkan_SDK: a build-time host tool only, never linked in,
#     never installed
#   - SPIRV-Headers is the running OS's cmake package
#   - VULKAN_SDK / CMAKE_PREFIX_PATH are unset for the build so nothing pulls
#     SDK headers or libraries back in
#
# Install (sudo): the 6 tools go to /usr/bin and every non-system shared
# library they resolve (recursively, via ldd) goes to /usr/lib.
# libvulkan.so.1 is never bundled — the OS loader is used, and the tree's
# LICENSE is installed to /usr/share/licenses/llama.cpp/.
#
# Usage: ./scripts/build-for-kanlinux.sh
# Build runs as a normal user; the install step uses sudo (overwrites a
# previously installed version).
#
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

log() { printf '[build-for-kanlinux] %s\n' "$*"; }
die() { printf '[build-for-kanlinux] ERROR: %s\n' "$*" >&2; exit 1; }

OUT_DIR="${PROJECT_ROOT}/out/ggmlvulkan-kanlinux"
BIN_DIR="${OUT_DIR}/bin"
OS_INCLUDE="${PROJECT_ROOT}/out/ggmlvulkan-kanlinux-os-include"
STAGE_DIR="${PROJECT_ROOT}/out/ggmlvulkan-kanlinux-stage"
TOOLS=(llama-server llama-cli llama-completion llama-bench llama-mtmd-cli llama-gguf-split)

# ---- Build-time / OS components: fail loudly, never fall back to the SDK ----
sdk_root="$(ls -d "${PROJECT_ROOT}"/prebuilts/Vulkan_SDK/*/x86_64 2>/dev/null | head -1 || true)"
[ -d "${sdk_root}" ] || die "Vulkan SDK not found: ${PROJECT_ROOT}/prebuilts/Vulkan_SDK"
[ -x "${sdk_root}/bin/glslc" ] \
    || die "glslc not found: ${sdk_root}/bin/glslc (build tool from the tree's Vulkan SDK)"
[ -f /usr/include/vulkan/vulkan.h ] || die "OS vulkan headers missing: /usr/include/vulkan"
[ -e /usr/lib/libvulkan.so ] || die "OS vulkan link library missing: /usr/lib/libvulkan.so"
[ -d /usr/share/cmake/SPIRV-Headers ] || die "OS SPIRV-Headers cmake package missing: /usr/share/cmake/SPIRV-Headers"
[ -d /usr/include/vk_video ] && [ -d /usr/include/spirv ] \
    || die "OS vulkan header set incomplete: /usr/include/{vk_video,spirv}"

# ---- Narrow include root: expose only vulkan/vk_video/spirv to the compiler ----
mkdir -p "${OS_INCLUDE}"
ln -sfn /usr/include/vulkan "${OS_INCLUDE}/vulkan"
ln -sfn /usr/include/vk_video "${OS_INCLUDE}/vk_video"
ln -sfn /usr/include/spirv "${OS_INCLUDE}/spirv"

# ---- Build (host-native) ----
log "building ggml-vulkan x86-64 → ${OUT_DIR}"
(
    unset CC CXX AR RANLIB CFLAGS CXXFLAGS LDFLAGS PKG_CONFIG_SYSROOT_DIR
    unset VULKAN_SDK CMAKE_PREFIX_PATH
    cmake -H"${PROJECT_ROOT}" -B"${OUT_DIR}" \
        -DCMAKE_BUILD_TYPE=Release \
        -DGGML_NATIVE=ON -DGGML_VULKAN=ON \
        -DLLAMA_CUDA=OFF -DGGML_OPENMP=OFF -DGGML_OPENCL=OFF \
        -DGGML_CCACHE=OFF -DLLAMA_CURL=OFF -DGGML_LLAMAFILE=ON \
        -DCMAKE_INSTALL_RPATH='$ORIGIN' -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON \
        -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_EXAMPLES=OFF \
        -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_APP=OFF \
        -DLLAMA_BUILD_UI=ON -DLLAMA_USE_PREBUILT_UI=OFF \
        -DLLAMA_OPENSSL=OFF \
        -DVulkan_INCLUDE_DIR="${OS_INCLUDE}" \
        -DVulkan_LIBRARY=/usr/lib/libvulkan.so \
        -DVulkan_GLSLC_EXECUTABLE="${sdk_root}/bin/glslc" \
        -DSPIRV-Headers_DIR=/usr/share/cmake/SPIRV-Headers \
        -DGGML_VULKAN_SPIRV_INCLUDE_DIR="${OS_INCLUDE}"
    make -C "${OUT_DIR}" -j"$(nproc)"
)

# ---- Verify RPATH: reject an absolute build-tree RPATH, it would load this
# tree's libraries at runtime instead of the installed ones ----
for tool in "${TOOLS[@]}"; do
    [ -x "${BIN_DIR}/${tool}" ] || die "build artifact missing: ${BIN_DIR}/${tool}"
    rpath="$(readelf -d "${BIN_DIR}/${tool}" \
        | sed -n 's/.*R\(UN\)\{0,1\}PATH[^[]*\[\(.*\)\].*/\2/p')"
    [ "${rpath}" = '$ORIGIN' ] \
        || die "${tool} RPATH is '${rpath:-<none>}', expected a lone \$ORIGIN"
done

# ---- Flat staging: tools and every non-system shared library they resolve,
# beside each other so $ORIGIN self-containment can be proven before install ----
declare -A COLLECTED=()
collect_deps() {
    local target="$1"
    local line needed resolved dest
    local lib_path="${STAGE_DIR}:${BIN_DIR}"
    while IFS= read -r line; do
        case "${line}" in
            *"not found"*)
                die "missing shared library dependency of ${target}: ${line}" ;;
            *"=>"*) ;;
            *) continue ;;
        esac
        needed="$(printf '%s' "${line%%=>*}" | tr -d ' \t')"
        resolved="$(printf '%s' "${line#*=>}" | tr -d ' \t' | sed 's/(0x.*$//')"
        [ -n "${needed}" ] && [ -n "${resolved}" ] || continue
        case "${needed}" in
            libvulkan.so.1) continue ;;   # OS loader, never bundled (soname clash)
        esac
        case "${resolved}" in
            /lib/*|/lib64/*|/usr/lib/*|/usr/lib64/*) continue ;;
        esac
        [ -n "${COLLECTED[${needed}]+x}" ] && continue
        COLLECTED[${needed}]=1
        dest="${STAGE_DIR}/${needed}"
        cp -L "${resolved}" "${dest}"
        log "stage: ${needed}"
        collect_deps "${dest}"
    done < <(LD_LIBRARY_PATH="${lib_path}" ldd "${target}")
}

rm -rf "${STAGE_DIR}"
mkdir -p "${STAGE_DIR}"
for tool in "${TOOLS[@]}"; do
    cp -L "${BIN_DIR}/${tool}" "${STAGE_DIR}/"
    log "stage: collecting ${tool} runtime libraries"
    collect_deps "${STAGE_DIR}/${tool}"
done

for tool in "${TOOLS[@]}"; do
    ver="$(env -i "${STAGE_DIR}/${tool}" --version 2>&1 | head -1 || true)"
    log "staged: ${ver}"
    env -i "${STAGE_DIR}/${tool}" --version >/dev/null 2>&1 \
        || die "${tool} does not run standalone from ${STAGE_DIR}"
    missing="$(env -i ldd "${STAGE_DIR}/${tool}" | grep -c 'not found' || true)"
    [ "${missing}" = "0" ] || die "ldd reports ${missing} unresolved libraries for ${tool}"
done

# ---- Install into the running OS (overwrite any previous version) ----
command -v sudo >/dev/null 2>&1 || die "sudo not found; needed to install into /usr"
log "installing to /usr/bin + /usr/lib (sudo)"
for tool in "${TOOLS[@]}"; do
    sudo install -m755 "${STAGE_DIR}/${tool}" "/usr/bin/${tool}"
done
for lib in "${STAGE_DIR}"/*.so*; do
    [ -e "${lib}" ] || continue
    sudo install -m755 "${lib}" "/usr/lib/$(basename "${lib}")"
done
sudo install -Dm644 "${PROJECT_ROOT}/LICENSE" /usr/share/licenses/llama.cpp/LICENSE

# ---- Verify the installed layout: standalone on the default search path ----
for tool in "${TOOLS[@]}"; do
    ver="$(env -i "/usr/bin/${tool}" --version 2>&1 | head -1 || true)"
    log "installed: ${ver}"
    env -i "/usr/bin/${tool}" --version >/dev/null 2>&1 \
        || die "${tool} does not run standalone from /usr/bin"
    missing="$(env -i ldd "/usr/bin/${tool}" | grep -c 'not found' || true)"
    [ "${missing}" = "0" ] || die "ldd reports ${missing} unresolved libraries for ${tool}"
done
vulkan_src="$(env -i ldd /usr/bin/llama-server | awk '$1 == "libvulkan.so.1" {print $3}')"
case "${vulkan_src}" in
    /usr/lib/*) ;;
    *) die "libvulkan.so.1 resolves to ${vulkan_src:-<nothing>}, expected the OS loader /usr/lib/libvulkan.so.1" ;;
esac

log "done: llama.cpp installed into the running OS (/usr/bin/llama-*)"
