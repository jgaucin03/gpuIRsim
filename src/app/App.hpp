#pragma once

/**
 * @file App.hpp
 * @brief Main application class for the GPU IR simulation
 * 
 * Coordinates the simulation, rendering, and UI components.
 * Manages the application lifecycle and user interaction.
 */

#include "util/Types.hpp"
#include "cuda/heat_solver.cuh"
#include "cuda/ir_renderer.cuh"
#include "render/GLRenderer.hpp"

#include <memory>
#include <vector>
#include <chrono>

namespace irsim {

/**
 * @brief Main application class
 * 
 * This class ties together all components of the IR simulation:
 * - Heat equation solver (CUDA)
 * - IR radiance renderer (CUDA)
 * - OpenGL visualization
 * - ImGui user interface
 */
class App {
public:
    App();
    ~App();
    
    // Non-copyable
    App(const App&) = delete;
    App& operator=(const App&) = delete;
    
    /**
     * @brief Initialize the application
     * @return true if initialization succeeded
     */
    bool initialize();
    
    /**
     * @brief Run the main application loop
     * @return Exit code (0 for success)
     */
    int run();
    
    /**
     * @brief Shutdown the application
     */
    void shutdown();

private:
    // Main loop components
    void processInput();
    void update();
    void render();
    void renderUI();
    
    // UI panels
    void renderSimulationPanel();
    void renderHeatSourcesPanel();
    void renderRenderingPanel();
    void renderStatsPanel();
    void renderHelpPanel();
    
    // Simulation control
    void resetSimulation();
    void resizeSimulation(int width, int height);
    
    // Heat source management
    void addHeatSource();
    void removeHeatSource(size_t index);
    void updateHeatSources();
    
    // Callbacks
    void onKeyPress(int key, int action);
    void onResize(int width, int height);
    void onMouseClick(double x, double y, int button, int action);
    
    // Time management
    void updateTiming();
    
    // Components
    GLRenderer m_renderer;
    cuda::HeatSolver m_heatSolver;
    cuda::IRRenderer m_irRenderer;
    
    // Simulation state
    GridParams m_gridParams;
    SimulationParams m_simParams;
    RenderParams m_renderParams;
    AppState m_appState;
    
    // Heat sources
    std::vector<HeatSource> m_heatSources;
    
    // OpenGL texture for display
    GLuint m_displayTexture;
    
    // Host buffer for CUDA -> GL transfer
    std::vector<unsigned char> m_hostImageBuffer;
    
    // Timing
    std::chrono::high_resolution_clock::time_point m_lastFrameTime;
    std::chrono::high_resolution_clock::time_point m_fpsUpdateTime;
    int m_fpsFrameCount;
    
    // Configuration
    static constexpr int DEFAULT_WINDOW_WIDTH = 1280;
    static constexpr int DEFAULT_WINDOW_HEIGHT = 720;
    static constexpr int DEFAULT_GRID_WIDTH = 512;
    static constexpr int DEFAULT_GRID_HEIGHT = 512;
};

} // namespace irsim

