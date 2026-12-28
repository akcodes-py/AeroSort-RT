cmake_minimum_required(VERSION 3.24)
project(AeroSort-RT LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_ARCHITECTURES 75)

if(NOT DEFINED TENSORRT_ROOT)
    set(TENSORRT_ROOT "C:/TensorRT-10.16.1.11" CACHE PATH "TensorRT root directory")
endif()

find_package(CUDAToolkit REQUIRED)

set(TRT_INCLUDE_DIR "${TENSORRT_ROOT}/include")
set(TRT_LIB_DIR "${TENSORRT_ROOT}/lib")
set(NVINFER_LIB "${TRT_LIB_DIR}/nvinfer_10.lib")

if(MSVC)
    add_compile_options(
        $<$<COMPILE_LANGUAGE:CXX>:/O2>
        $<$<COMPILE_LANGUAGE:CXX>:/W3>
        $<$<COMPILE_LANGUAGE:CXX>:/EHsc>
        $<$<COMPILE_LANGUAGE:CXX>:/D_CRT_SECURE_NO_WARNINGS>
        $<$<COMPILE_LANGUAGE:CXX>:/DNOMINMAX>
        $<$<COMPILE_LANGUAGE:CUDA>:-O3>
        $<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math>
        $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/W3>
    )
endif()

include_directories(
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${TRT_INCLUDE_DIR}
    ${CUDAToolkit_INCLUDE_DIRS}
)

add_executable(device_query src/device_query.cu)
target_link_libraries(device_query PRIVATE CUDA::cudart CUDA::nvtx3)

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/preprocess_v1_naive.cu" AND
   EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/preprocess_v2_fused.cu" AND
   EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/frame_io.cpp" AND
   EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_preprocess.cpp")
    add_executable(test_preprocess
        tests/test_preprocess.cpp
        src/preprocess_v1_naive.cu
        src/preprocess_v2_fused.cu
        src/frame_io.cpp
    )
    target_link_libraries(test_preprocess PRIVATE CUDA::cudart)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/postprocess_nms.cu" AND
   EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_postprocess.cpp")
    add_executable(test_postprocess
        tests/test_postprocess.cpp
        src/postprocess_nms.cu
    )
    target_link_libraries(test_postprocess PRIVATE CUDA::cudart)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/main.cpp" AND
   EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/trt_engine.cpp" AND
   EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/diverter_sim.cpp")
    add_executable(AeroSort-RT
        src/main.cpp
        src/frame_io.cpp
        src/preprocess_v1_naive.cu
        src/preprocess_v2_fused.cu
        src/trt_engine.cpp
        src/postprocess_nms.cu
        src/diverter_sim.cpp
    )
    target_link_libraries(AeroSort-RT PRIVATE
        CUDA::cudart
        CUDA::nvtx3
        ${NVINFER_LIB}
    )
    if(EXISTS "${TRT_LIB_DIR}/nvinfer_10.dll")
        add_custom_command(TARGET AeroSort-RT POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${TRT_LIB_DIR}/nvinfer_10.dll"
            "$<TARGET_FILE_DIR:AeroSort-RT>"
        )
    endif()
endif()
