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

enable_testing()
foreach(example vector_affine reduce_sum fused_affine_relu row_softmax)
    add_test(NAME ${example} COMMAND ${example})
    set_tests_properties(${example} PROPERTIES TIMEOUT 180 RUN_SERIAL TRUE)
endforeach()
