cmake_minimum_required(VERSION 3.16)

# 与 CANN 8.5 的官方 .asc 算子直调示例使用相同的 ASC CMake 入口。
find_package(ASC REQUIRED HINTS
    "$ENV{ASCEND_INSTALL_PATH}/compiler/tikcpp/ascendc_kernel_cmake"
    "$ENV{ASCEND_HOME_PATH}/compiler/tikcpp/ascendc_kernel_cmake"
    "$ENV{ASCEND_HOME_DIR}/compiler/tikcpp/ascendc_kernel_cmake"
)
project(cuda_to_ascendc LANGUAGES ASC CXX)

set(NPU_ARCH "dav-2201" CACHE STRING "NPU architecture; Atlas A2/910B uses dav-2201")
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

function(add_learning_example name source)
    add_executable(${name} ${source})
    target_compile_options(${name} PRIVATE
        $<$<COMPILE_LANGUAGE:ASC>:--npu-arch=${NPU_ARCH}>
        $<$<COMPILE_LANGUAGE:ASC>:-std=c++17>
        -O2
        -ffp-contract=off
    )
    target_link_libraries(${name} PRIVATE ascendcl)
endfunction()

add_learning_example(vector_affine 01_vector_affine/vector_affine.asc)
add_learning_example(reduce_sum 02_reduce_sum/reduce_sum.asc)
add_learning_example(fused_affine_relu 03_fusion/fused_affine_relu.asc)
add_learning_example(row_softmax 04_softmax/row_softmax.asc)
add_learning_example(online_softmax 05_online_softmax/online_softmax.asc)
add_learning_example(fused_rmsnorm 06_fused_rmsnorm/fused_rmsnorm.asc)
add_learning_example(rope 07_rope/rope.asc)
add_learning_example(matmul_bias 08_matmul/matmul_bias.asc)
add_learning_example(flash_prefill 09_flash_prefill/flash_prefill.asc)
add_learning_example(paged_decode 10_paged_decode/paged_decode.asc)

set(platform_examples online_softmax fused_rmsnorm rope matmul_bias flash_prefill paged_decode)
foreach(example IN LISTS platform_examples)
    target_link_libraries(${example} PRIVATE tiling_api platform)
endforeach()
target_link_libraries(matmul_bias PRIVATE register m dl)

enable_testing()
foreach(example vector_affine reduce_sum fused_affine_relu row_softmax ${platform_examples})
    add_test(NAME ${example} COMMAND ${example})
    set_tests_properties(${example} PROPERTIES TIMEOUT 180 RUN_SERIAL TRUE)
endforeach()
