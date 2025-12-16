cmake_minimum_required(VERSION 3.25)

# =============================================================================
# GPU-Accelerated Infrared Image Synthesis Pipeline
# ECE 6360 - Parallel Algorithms for GPUs and Heterogeneous Systems
# University of Houston, Fall 2025
# =============================================================================

project(gpu-ir-sim
    VERSION 1.0.0
    LANGUAGES CXX CUDA
    DESCRIPTION "GPU-accelerated physics-based infrared image synthesis"
)

# -----------------------------------------------------------------------------
# C++ and CUDA Standards
# -----------------------------------------------------------------------------
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Enable CUDA separable compilation for larger projects
set(CMAKE_CUDA_SEPARABLE_COMPILATION ON)

# -----------------------------------------------------------------------------
# Build Configuration
# -----------------------------------------------------------------------------
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# CUDA architecture - target common modern GPUs
# Adjust based on your hardware (e.g., 75 for Turing, 86 for Ampere, 89 for Ada)
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES "75;86;89" CACHE STRING "CUDA architectures" FORCE)
endif()

# -----------------------------------------------------------------------------
# Find Dependencies (via vcpkg)
# -----------------------------------------------------------------------------
find_package(OpenGL REQUIRED)
find_package(glfw3 CONFIG REQUIRED)
find_package(GLEW REQUIRED)
find_package(glm CONFIG REQUIRED)
find_package(imgui CONFIG REQUIRED)

# Find CUDA Toolkit
find_package(CUDAToolkit REQUIRED)

# -----------------------------------------------------------------------------
# Source Files
# -----------------------------------------------------------------------------
set(CUDA_SOURCES
    src/cuda/heat_solver.cu
    src/cuda/ir_renderer.cu
)

set(CPP_SOURCES
    src/main.cpp
    src/app/App.cpp
    src/render/GLRenderer.cpp
)

set(HEADER_FILES
    src/cuda/heat_solver.cuh
    src/cuda/ir_renderer.cuh
    src/app/App.hpp
    src/render/GLRenderer.hpp
    src/util/CudaCheck.hpp
    src/util/Types.hpp
)

# -----------------------------------------------------------------------------
# Executable Target
# -----------------------------------------------------------------------------
add_executable(${PROJECT_NAME}
    ${CUDA_SOURCES}
    ${CPP_SOURCES}
    ${HEADER_FILES}
)

# Include directories
target_include_directories(${PROJECT_NAME} PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CUDAToolkit_INCLUDE_DIRS}
)

# -----------------------------------------------------------------------------
# Link Libraries
# -----------------------------------------------------------------------------
target_link_libraries(${PROJECT_NAME} PRIVATE
    OpenGL::GL
    glfw
    GLEW::GLEW
    glm::glm
    imgui::imgui
    CUDA::cudart
)

# Platform-specific linking
if(WIN32)
    target_link_libraries(${PROJECT_NAME} PRIVATE
        CUDA::cuda_driver
    )
endif()

# -----------------------------------------------------------------------------
# CUDA Compiler Flags
# -----------------------------------------------------------------------------
target_compile_options(${PROJECT_NAME} PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:
        --extended-lambda
        --expt-relaxed-constexpr
        $<$<CONFIG:Debug>:-G -g>
        $<$<CONFIG:Release>:-O3 --use_fast_math>
    >
)

# Platform-specific CUDA host compiler flags
if(MSVC)
    target_compile_options(${PROJECT_NAME} PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/W3>
    )
else()
    target_compile_options(${PROJECT_NAME} PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall>
    )
endif()

# C++ compiler warnings
target_compile_options(${PROJECT_NAME} PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:
        $<$<CXX_COMPILER_ID:GNU,Clang>:-Wall -Wextra -Wpedantic>
        $<$<CXX_COMPILER_ID:MSVC>:/W3>
    >
)

# -----------------------------------------------------------------------------
# Copy Shaders and Assets to Build Directory
# -----------------------------------------------------------------------------
add_custom_command(TARGET ${PROJECT_NAME} POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_directory
        ${CMAKE_SOURCE_DIR}/shaders
        $<TARGET_FILE_DIR:${PROJECT_NAME}>/shaders
    COMMENT "Copying shaders to build directory"
)

add_custom_command(TARGET ${PROJECT_NAME} POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_directory
        ${CMAKE_SOURCE_DIR}/assets
        $<TARGET_FILE_DIR:${PROJECT_NAME}>/assets
    COMMENT "Copying assets to build directory"
)

# -----------------------------------------------------------------------------
# Optional: 3D Extension (Compile-time flag)
# -----------------------------------------------------------------------------
option(ENABLE_3D_EXTENSION "Enable experimental 3D heat solver extension" OFF)
if(ENABLE_3D_EXTENSION)
    target_compile_definitions(${PROJECT_NAME} PRIVATE ENABLE_3D_SOLVER)
    message(STATUS "3D solver extension ENABLED (experimental)")
endif()

# -----------------------------------------------------------------------------
# Installation
# -----------------------------------------------------------------------------
install(TARGETS ${PROJECT_NAME}
    RUNTIME DESTINATION bin
)

install(DIRECTORY shaders/ DESTINATION bin/shaders)
install(DIRECTORY assets/ DESTINATION bin/assets)

# -----------------------------------------------------------------------------
# Summary
# -----------------------------------------------------------------------------
message(STATUS "")
message(STATUS "=== GPU-IR-SIM Build Configuration ===")
message(STATUS "Build type:          ${CMAKE_BUILD_TYPE}")
message(STATUS "CUDA architectures:  ${CMAKE_CUDA_ARCHITECTURES}")
message(STATUS "C++ Standard:        ${CMAKE_CXX_STANDARD}")
message(STATUS "CUDA Toolkit:        ${CUDAToolkit_VERSION}")
message(STATUS "3D Extension:        ${ENABLE_3D_EXTENSION}")
message(STATUS "=======================================")
message(STATUS "")

