cmake_minimum_required(VERSION 3.24)
set(CMAKE_CUDA_ARCHITECTURES 120a CACHE STRING "" FORCE)
project(q4d LANGUAGES CXX CUDA)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -lineinfo --expt-relaxed-constexpr")
add_executable(bw_stream microbench/bw_stream.cu)

# ---- libllama（固定在服务器 ~/src/llama.cpp 的构建；LLAMA_DIR 可覆盖）
set(LLAMA_DIR "$ENV{HOME}/src/llama.cpp" CACHE PATH "llama.cpp source+build tree")
find_package(CUDAToolkit REQUIRED)
add_executable(q4d_probe tools/q4d_probe.cpp)
target_include_directories(q4d_probe PRIVATE ${LLAMA_DIR}/include ${LLAMA_DIR}/src ${LLAMA_DIR}/ggml/include)
target_link_directories(q4d_probe PRIVATE ${LLAMA_DIR}/build/bin)
target_link_libraries(q4d_probe PRIVATE llama ggml ggml-base ggml-cpu CUDA::cudart)
set_target_properties(q4d_probe PROPERTIES BUILD_RPATH ${LLAMA_DIR}/build/bin)

# ---- q4d 引擎（M1：朴素正确版）
add_library(q4d STATIC src/q4d/model.cpp src/q4d/decode.cpp src/q4d/gemv.cu src/q4d/kernels.cu src/q4d/qsa_idx.cu src/q4d/gemv8.cu)
target_include_directories(q4d PUBLIC src ${LLAMA_DIR}/include ${LLAMA_DIR}/src ${LLAMA_DIR}/ggml/include)
target_link_directories(q4d PUBLIC ${LLAMA_DIR}/build/bin)
target_link_libraries(q4d PUBLIC llama ggml ggml-base ggml-cpu CUDA::cudart)
add_executable(q4d_diff tools/q4d_diff.cpp)
target_link_libraries(q4d_diff PRIVATE q4d)
set_target_properties(q4d_diff PROPERTIES BUILD_RPATH ${LLAMA_DIR}/build/bin)
add_executable(q4d_bench tools/q4d_bench.cpp)
target_link_libraries(q4d_bench PRIVATE q4d)
set_target_properties(q4d_bench PROPERTIES BUILD_RPATH ${LLAMA_DIR}/build/bin)
<<<<<<< HEAD
add_executable(gemv8_bench tools/gemv8_bench.cpp)
target_link_libraries(gemv8_bench PRIVATE q4d)
set_target_properties(gemv8_bench PROPERTIES BUILD_RPATH ${LLAMA_DIR}/build/bin)
=======
add_executable(gemv2_bench microbench/gemv2_bench.cu)
target_link_libraries(gemv2_bench PRIVATE q4d)
set_target_properties(gemv2_bench PROPERTIES BUILD_RPATH ${LLAMA_DIR}/build/bin)
>>>>>>> attempt/gemv2-sol
