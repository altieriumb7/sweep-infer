cmake_minimum_required(VERSION 3.18)
project(sweep VERSION 2.2.0 LANGUAGES C CXX)

set(CMAKE_C_STANDARD 11)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

option(SWEEP_PORTABLE "Build portable binaries without -march=native or AVX2 hard requirement" OFF)
option(SWEEP_ENABLE_CUDA "Build multi-architecture CUDA kernels if CUDA toolkit is present" ON)

# Detect target architecture cleanly (x86_64 vs ARM64/aarch64 vs generic)
string(TOLOWER "${CMAKE_SYSTEM_PROCESSOR}" SWEEP_PROC_LOWER)

if(MSVC)
    add_compile_options(/O2)
    if(SWEEP_PROC_LOWER MATCHES "amd64|x86_64|x64" AND NOT SWEEP_PORTABLE)
        add_compile_options(/arch:AVX2)
    endif()
else()
    add_compile_options(-O3 -fPIC)
    if(SWEEP_PROC_LOWER MATCHES "x86_64|amd64|i.86")
        if(NOT SWEEP_PORTABLE)
            add_compile_options(-mavx2 -mfma -msse4.2)
        endif()
    elseif(SWEEP_PROC_LOWER MATCHES "aarch64|arm64")
        # NEON is mandatory on AArch64; enable ARMv8.1/CRC32 when supported unless portable
        if(NOT SWEEP_PORTABLE AND NOT APPLE)
            include(CheckCCompilerFlag)
            check_c_compiler_flag("-march=armv8-a+crc" HAS_ARM_CRC)
            if(HAS_ARM_CRC)
                add_compile_options(-march=armv8-a+crc)
            endif()
        endif()
    endif()
endif()

include_directories(
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/synaptic_fold/kernels
)

set(SWEEP_KERNEL_SOURCES
    synaptic_fold/kernels/synaptic_entropy_topk_avx2.c
    synaptic_fold/kernels/synaptic_ngram_router_avx2.c
    synaptic_fold/kernels/synaptic_tree_avx2.c
    synaptic_fold/kernels/synaptic_column_avx2.c
)

set(SWEEP_SOURCES
    src/sweep.c
    src/sweep_router.c
    ${SWEEP_KERNEL_SOURCES}
)

add_library(sweep SHARED ${SWEEP_SOURCES})
set_target_properties(sweep PROPERTIES
    VERSION ${PROJECT_VERSION}
    SOVERSION 2
    OUTPUT_NAME "sweep"
)
target_compile_definitions(sweep PRIVATE SWEEP_BUILD_DLL)

if(UNIX AND NOT APPLE)
    target_link_libraries(sweep PRIVATE dl m)
elseif(APPLE)
    target_link_libraries(sweep PRIVATE m)
endif()

# Optional multi-architecture CUDA kernel library
if(SWEEP_ENABLE_CUDA)
    include(CheckLanguage)
    check_language(CUDA)
    if(CMAKE_CUDA_COMPILER)
        # Configure multi-arch CUDA targets BEFORE enable_language(CUDA) so CMake
        # does not default to legacy SM 52.
        if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES OR CMAKE_CUDA_ARCHITECTURES STREQUAL "")
            set(_SWEEP_USER_CUDA_ARCHS "")
        else()
            set(_SWEEP_USER_CUDA_ARCHS "${CMAKE_CUDA_ARCHITECTURES}")
        endif()
        enable_language(CUDA)
        set(CMAKE_CUDA_STANDARD 17)
        if(_SWEEP_USER_CUDA_ARCHS)
            set(CMAKE_CUDA_ARCHITECTURES "${_SWEEP_USER_CUDA_ARCHS}")
        elseif(CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL "12.8")
            set(CMAKE_CUDA_ARCHITECTURES 75 80 86 89 90 100 120)
        else()
            set(CMAKE_CUDA_ARCHITECTURES 75 80 86 89 90)
        endif()
        add_library(sweep_cuda_kernels SHARED
            synaptic_fold/kernels/synaptic_entropy_topk_cuda_opt.cu
        )
        set_target_properties(sweep_cuda_kernels PROPERTIES
            CUDA_SEPARABLE_COMPILATION OFF
            CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}"
            OUTPUT_NAME "sweep_cuda_kernels"
        )
        install(TARGETS sweep_cuda_kernels DESTINATION lib)
        message(STATUS "SWEEP CUDA kernels enabled for architectures: ${CMAKE_CUDA_ARCHITECTURES}")
    endif()
endif()

install(TARGETS sweep DESTINATION lib)
install(FILES include/sweep.h DESTINATION include)

message(STATUS "SWEEP v${PROJECT_VERSION} configured for ${CMAKE_SYSTEM_NAME} (${CMAKE_SYSTEM_PROCESSOR}).")
