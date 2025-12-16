/**
 * @file main.cpp
 * @brief Entry point for the GPU IR simulation application
 * 
 * GPU-Accelerated Physics-Based Infrared Image Synthesis Pipeline
 * 
 * ECE 6360: Parallel Algorithms for GPUs and Heterogeneous Systems
 * University of Houston - Fall 2025
 * 
 * This application demonstrates:
 *   - 2D heat equation solving using finite difference methods on GPU
 *   - IR radiance computation via Stefan-Boltzmann law
 *   - Real-time CUDA-OpenGL interoperability
 *   - Interactive ImGui-based control panel
 * 
 * Build Instructions:
 *   cmake -B build -S . -DCMAKE_TOOLCHAIN_FILE=<vcpkg>/scripts/buildsystems/vcpkg.cmake
 *   cmake --build build --config Release
 * 
 * Usage:
 *   ./gpu-ir-sim
 * 
 * Keyboard Controls:
 *   Space - Pause/Resume simulation
 *   R     - Reset simulation
 *   H     - Toggle UI
 *   1/2/3 - Switch visualization mode
 *   Esc   - Exit
 */

#include "app/App.hpp"

#include <iostream>
#include <cstdlib>

/**
 * @brief Application entry point
 */
int main(int argc, char* argv[]) {
    (void)argc;  // Unused
    (void)argv;  // Unused
    
    try {
        irsim::App app;
        
        if (!app.initialize()) {
            std::cerr << "Failed to initialize application" << std::endl;
            return EXIT_FAILURE;
        }
        
        int result = app.run();
        
        app.shutdown();
        
        return result;
        
    } catch (const std::exception& e) {
        std::cerr << "Fatal error: " << e.what() << std::endl;
        return EXIT_FAILURE;
    } catch (...) {
        std::cerr << "Unknown fatal error" << std::endl;
        return EXIT_FAILURE;
    }
}


