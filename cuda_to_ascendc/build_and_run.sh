#!/usr/bin/env bash
set -eo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
TARGET="${1:-all}"
ACTION="${2:-run}"
case "$TARGET" in
  all|vector_affine|reduce_sum|fused_affine_relu|row_softmax|online_softmax|fused_rmsnorm|rope|matmul_bias|flash_prefill|paged_decode) ;;
  *) echo "Usage: bash build_and_run.sh [all|vector_affine|reduce_sum|fused_affine_relu|row_softmax|online_softmax|fused_rmsnorm|rope|matmul_bias|flash_prefill|paged_decode] [run|build-only|profile]" >&2; exit 2 ;;
esac
case "$ACTION" in
  run|build-only) ;;
  profile) if [[ "$TARGET" != fused_rmsnorm && "$TARGET" != matmul_bias ]]; then
      echo "profile requires fused_rmsnorm or matmul_bias" >&2; exit 2
    fi ;;
  *) echo "Second argument must be run, build-only or profile" >&2; exit 2 ;;
esac
if (( $# > 2 )); then echo "Too many arguments" >&2; exit 2; fi

# 优先使用 JupyterLab 镜像已有的环境；不安装或更改 CANN。
if ! command -v bisheng >/dev/null 2>&1; then
    for env_file in \
        "${ASCEND_INSTALL_PATH:-/usr/local/Ascend/cann}/bin/setenv.bash" \
        "${ASCEND_HOME_PATH:-/usr/local/Ascend/ascend-toolkit/latest}/bin/setenv.bash" \
        /usr/local/Ascend/ascend-toolkit/set_env.sh \
        /usr/local/Ascend/ascend-toolkit/latest/bin/setenv.bash \
        /usr/local/Ascend/cann/set_env.sh; do
        if [[ -f "$env_file" ]]; then
            source "$env_file"
            if command -v bisheng >/dev/null 2>&1; then break; fi
        fi
    done
fi
set -u
for tool in cmake bisheng; do
    if ! command -v "$tool" >/dev/null 2>&1; then
        echo "Missing $tool. Source the CANN environment for your installation first; see README.md." >&2
        exit 1
    fi
done

# 某些镜像只设置 ASCEND_HOME_PATH；为官方 ASC CMake 提供统一的安装根目录。
if [[ -z "${ASCEND_INSTALL_PATH:-}" ]]; then
    if [[ -n "${ASCEND_HOME_PATH:-}" ]]; then
        export ASCEND_INSTALL_PATH="$ASCEND_HOME_PATH"
    elif [[ -n "${ASCEND_HOME_DIR:-}" ]]; then
        export ASCEND_INSTALL_PATH="$ASCEND_HOME_DIR"
    elif [[ -d /usr/local/Ascend/cann/compiler/tikcpp/ascendc_kernel_cmake ]]; then
        export ASCEND_INSTALL_PATH=/usr/local/Ascend/cann
    else
        export ASCEND_INSTALL_PATH=/usr/local/Ascend/ascend-toolkit/latest
    fi
fi

BUILD_DIR="$ROOT_DIR/build"
cmake -S "$ROOT_DIR" -B "$BUILD_DIR" -DNPU_ARCH="${NPU_ARCH:-dav-2201}"
if [[ "$TARGET" == all ]]; then
    cmake --build "$BUILD_DIR" --parallel "${BUILD_JOBS:-4}"
else
    cmake --build "$BUILD_DIR" --target "$TARGET" --parallel "${BUILD_JOBS:-4}"
fi
if [[ "$ACTION" == build-only ]]; then exit 0; fi
if [[ "$TARGET" == all ]]; then
    # 顺序测试，避免同一卡上多个独立进程互相影响计时和设备重置。
    (cd "$BUILD_DIR" && ctest --output-on-failure -j 1)
else
    "$BUILD_DIR/$TARGET"
    if [[ "$ACTION" == profile && "$TARGET" == matmul_bias ]]; then
        mkdir -p "$ROOT_DIR/profiler_output"
        RUN_DIR="$(mktemp -d "$ROOT_DIR/profiler_output/matmul_XXXXXX")"
        echo "L2 Cache reports: $RUN_DIR"
        for order in row grouped; do
            mkdir -p "$RUN_DIR/$order"
            msprof --ai-core=on --aic-metrics=L2Cache --output="$RUN_DIR/$order" \
                "$BUILD_DIR/matmul_bias" --profile "$order"
        done
    elif [[ "$ACTION" == profile ]]; then
        python3 "$ROOT_DIR/06_fused_rmsnorm/profile_hbm.py"
    fi
fi
