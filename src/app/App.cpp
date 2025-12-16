/**
 * @file App.cpp
 * @brief Main application implementation
 */

#include "app/App.hpp"
#include "util/CudaCheck.hpp"

#include <imgui.h>
#include <GLFW/glfw3.h>

#include <iostream>
#include <algorithm>
#include <cmath>

namespace irsim {

App::App()
    : m_displayTexture(0)
    , m_fpsFrameCount(0)
{
    // Initialize grid parameters
    m_gridParams.width = DEFAULT_GRID_WIDTH;
    m_gridParams.height = DEFAULT_GRID_HEIGHT;
    m_gridParams.dx = 1.0f;
    m_gridParams.dy = 1.0f;
    
    // Initialize simulation parameters
    m_simParams.dt = 0.1f;
    m_simParams.alpha = 0.1f;
    m_simParams.stepsPerFrame = 5;
    m_simParams.ambientTemperature = 293.15f;  // 20°C
    m_simParams.bcTemperature = 293.15f;
    m_simParams.bcFlux = 0.0f;
    m_simParams.bcLeft = BoundaryCondition::Dirichlet;
    m_simParams.bcRight = BoundaryCondition::Dirichlet;
    m_simParams.bcTop = BoundaryCondition::Dirichlet;
    m_simParams.bcBottom = BoundaryCondition::Dirichlet;
    
    // Initialize render parameters
    m_renderParams.mode = VisualizationMode::Temperature;
    m_renderParams.palette = ColorPalette::Ironbow;
    m_renderParams.tempMin = 280.0f;
    m_renderParams.tempMax = 350.0f;
    m_renderParams.autoRange = true;
    m_renderParams.globalEmissivity = 0.95f;
    
    // Add default heat sources
    HeatSource defaultSource;
    defaultSource.position = glm::vec2(0.5f, 0.5f);
    defaultSource.intensity = 50.0f;
    defaultSource.radius = 0.08f;
    defaultSource.type = HeatSourceType::Point;
    defaultSource.enabled = true;
    m_heatSources.push_back(defaultSource);
    
    // Add a sun source (disabled by default)
    HeatSource sunSource;
    sunSource.position = glm::vec2(0.5f, 0.0f);
    sunSource.intensity = 20.0f;
    sunSource.radius = 1.0f;
    sunSource.type = HeatSourceType::Sun;
    sunSource.angle = 45.0f;
    sunSource.enabled = false;
    m_heatSources.push_back(sunSource);
}

App::~App() {
    shutdown();
}

bool App::initialize() {
    std::cout << "=== GPU IR Simulation ===" << std::endl;
    std::cout << "ECE 6360 - University of Houston" << std::endl;
    std::cout << std::endl;
    
    // Print CUDA device info
    cuda::printDeviceInfo();
    
    // Initialize OpenGL renderer
    if (!m_renderer.initialize(DEFAULT_WINDOW_WIDTH, DEFAULT_WINDOW_HEIGHT,
                               "GPU IR Simulation - ECE 6360")) {
        std::cerr << "Failed to initialize OpenGL renderer" << std::endl;
        return false;
    }
    
    // Set callbacks
    m_renderer.setKeyCallback([this](int key, int action) {
        onKeyPress(key, action);
    });
    m_renderer.setResizeCallback([this](int width, int height) {
        onResize(width, height);
    });
    m_renderer.setMouseCallback([this](double x, double y, int button, int action) {
        onMouseClick(x, y, button, action);
    });
    
    // Create display texture
    m_displayTexture = m_renderer.createTexture(m_gridParams.width, m_gridParams.height);
    if (m_displayTexture == 0) {
        std::cerr << "Failed to create display texture" << std::endl;
        return false;
    }
    
    // Allocate host buffer for CUDA -> GL transfer
    m_hostImageBuffer.resize(m_gridParams.width * m_gridParams.height * 4);
    
    // Initialize CUDA components
    try {
        m_heatSolver.initialize(m_gridParams, m_simParams);
        m_irRenderer.initialize(m_gridParams.width, m_gridParams.height);
        
        // Set initial heat sources
        updateHeatSources();
        
    } catch (const cuda::CudaException& e) {
        std::cerr << "CUDA initialization error: " << e.what() << std::endl;
        return false;
    }
    
    // Initialize timing
    m_lastFrameTime = std::chrono::high_resolution_clock::now();
    m_fpsUpdateTime = m_lastFrameTime;
    
    std::cout << "Application initialized successfully" << std::endl;
    std::cout << "Grid size: " << m_gridParams.width << " x " << m_gridParams.height << std::endl;
    std::cout << std::endl;
    
    return true;
}

void App::shutdown() {
    // Delete texture
    if (m_displayTexture) {
        m_renderer.deleteTexture(m_displayTexture);
        m_displayTexture = 0;
    }
    
    // Clear host buffer
    m_hostImageBuffer.clear();
    
    // Shutdown renderer
    m_renderer.shutdown();
}

int App::run() {
    m_appState.isRunning = true;
    
    while (m_appState.isRunning && !m_renderer.shouldClose()) {
        updateTiming();
        processInput();
        
        if (!m_appState.isPaused) {
            update();
        }
        
        render();
    }
    
    return 0;
}

void App::processInput() {
    // Input is handled via callbacks
}

void App::update() {
    if (m_appState.needsReset) {
        resetSimulation();
        m_appState.needsReset = false;
    }
    
    auto startTime = std::chrono::high_resolution_clock::now();
    
    try {
        // Run simulation steps
        m_heatSolver.step(m_simParams.stepsPerFrame);
        m_simParams.simulationTime += m_simParams.dt * m_simParams.stepsPerFrame;
        
        // Get temperature stats
        m_heatSolver.getTemperatureStats(
            m_appState.minTemperature,
            m_appState.maxTemperature,
            m_appState.avgTemperature
        );
        
        // Update auto-range if enabled
        if (m_renderParams.autoRange) {
            m_renderParams.tempMin = m_appState.minTemperature;
            m_renderParams.tempMax = m_appState.maxTemperature;
        }
        
    } catch (const cuda::CudaException& e) {
        std::cerr << "Simulation error: " << e.what() << std::endl;
        m_appState.isPaused = true;
    }
    
    auto endTime = std::chrono::high_resolution_clock::now();
    m_appState.simulationTime = std::chrono::duration<float, std::milli>(
        endTime - startTime).count();
}

void App::render() {
    m_renderer.beginFrame();
    
    auto startTime = std::chrono::high_resolution_clock::now();
    
    try {
        // Render IR image to device buffer
        m_irRenderer.render(
            m_heatSolver.getTemperatureBuffer(),
            m_renderParams
        );
        
        // Copy to host buffer
        m_irRenderer.copyImageToHost(m_hostImageBuffer.data());
        
        // Upload to GL texture
        m_renderer.updateTexture(
            m_displayTexture,
            m_gridParams.width,
            m_gridParams.height,
            m_hostImageBuffer.data()
        );
        
    } catch (const cuda::CudaException& e) {
        std::cerr << "Rendering error: " << e.what() << std::endl;
    }
    
    auto endTime = std::chrono::high_resolution_clock::now();
    m_appState.renderTime = std::chrono::duration<float, std::milli>(
        endTime - startTime).count();
    
    // Render the texture to screen
    m_renderer.renderTexture(m_displayTexture);
    
    // Render UI
    if (m_appState.showUI) {
        renderUI();
    }
    
    m_renderer.endFrame();
    m_appState.frameCount++;
}

void App::renderUI() {
    m_renderer.beginImGui();
    
    // Main control panel
    ImGui::SetNextWindowPos(ImVec2(10, 10), ImGuiCond_FirstUseEver);
    ImGui::SetNextWindowSize(ImVec2(320, 600), ImGuiCond_FirstUseEver);
    
    if (ImGui::Begin("Control Panel", &m_appState.showUI)) {
        renderSimulationPanel();
        renderHeatSourcesPanel();
        renderRenderingPanel();
        renderStatsPanel();
        renderHelpPanel();
    }
    ImGui::End();
    
    m_renderer.endImGui();
}

void App::renderSimulationPanel() {
    if (ImGui::CollapsingHeader("Simulation", ImGuiTreeNodeFlags_DefaultOpen)) {
        // Play/Pause button
        if (ImGui::Button(m_appState.isPaused ? "Play" : "Pause", ImVec2(100, 0))) {
            m_appState.isPaused = !m_appState.isPaused;
        }
        ImGui::SameLine();
        if (ImGui::Button("Reset", ImVec2(100, 0))) {
            m_appState.needsReset = true;
        }
        
        ImGui::Separator();
        
        // Time step
        float maxDt = m_simParams.maxStableTimestep(m_gridParams);
        ImGui::Text("Stability limit: dt <= %.4f", maxDt);
        
        if (ImGui::SliderFloat("Time Step (dt)", &m_simParams.dt, 0.001f, maxDt * 1.5f, "%.4f")) {
            if (m_simParams.dt > maxDt) {
                ImGui::TextColored(ImVec4(1, 0.3f, 0.3f, 1), "WARNING: Unstable!");
            }
            m_heatSolver.updateParams(m_simParams);
        }
        
        // Thermal diffusivity
        if (ImGui::SliderFloat("Diffusivity (alpha)", &m_simParams.alpha, 0.01f, 1.0f, "%.3f")) {
            m_heatSolver.updateParams(m_simParams);
        }
        
        // Steps per frame
        ImGui::SliderInt("Steps/Frame", &m_simParams.stepsPerFrame, 1, 50);
        
        ImGui::Separator();
        
        // Boundary conditions
        ImGui::Text("Boundary Conditions:");
        
        const char* bcNames[] = { "Dirichlet (Fixed T)", "Neumann (Fixed Flux)" };
        int bcLeft = static_cast<int>(m_simParams.bcLeft);
        if (ImGui::Combo("Left/Right", &bcLeft, bcNames, 2)) {
            m_simParams.bcLeft = static_cast<BoundaryCondition>(bcLeft);
            m_simParams.bcRight = static_cast<BoundaryCondition>(bcLeft);
            m_heatSolver.updateParams(m_simParams);
        }
        
        int bcTop = static_cast<int>(m_simParams.bcTop);
        if (ImGui::Combo("Top/Bottom", &bcTop, bcNames, 2)) {
            m_simParams.bcTop = static_cast<BoundaryCondition>(bcTop);
            m_simParams.bcBottom = static_cast<BoundaryCondition>(bcTop);
            m_heatSolver.updateParams(m_simParams);
        }
        
        // BC temperature (Dirichlet)
        float bcTempC = m_simParams.bcTemperature - 273.15f;
        if (ImGui::SliderFloat("BC Temp (C)", &bcTempC, -20.0f, 100.0f, "%.1f")) {
            m_simParams.bcTemperature = bcTempC + 273.15f;
            m_heatSolver.updateParams(m_simParams);
        }
        
        // Ambient temperature
        float ambientC = m_simParams.ambientTemperature - 273.15f;
        if (ImGui::SliderFloat("Ambient (C)", &ambientC, -20.0f, 50.0f, "%.1f")) {
            m_simParams.ambientTemperature = ambientC + 273.15f;
        }
        
        ImGui::Separator();
        
        // Grid size (requires restart)
        ImGui::Text("Grid Size (restart required):");
        static int gridSize = 512;
        const char* gridSizes[] = { "128", "256", "512", "1024", "2048" };
        const int gridValues[] = { 128, 256, 512, 1024, 2048 };
        int currentIdx = 2;  // Default 512
        for (int i = 0; i < 5; i++) {
            if (gridValues[i] == m_gridParams.width) currentIdx = i;
        }
        if (ImGui::Combo("Resolution", &currentIdx, gridSizes, 5)) {
            gridSize = gridValues[currentIdx];
            if (gridSize != m_gridParams.width) {
                resizeSimulation(gridSize, gridSize);
            }
        }
    }
}

void App::renderHeatSourcesPanel() {
    if (ImGui::CollapsingHeader("Heat Sources", ImGuiTreeNodeFlags_DefaultOpen)) {
        if (ImGui::Button("Add Source") && m_heatSources.size() < 32) {
            addHeatSource();
        }
        
        ImGui::Separator();
        
        bool sourcesChanged = false;
        
        for (size_t i = 0; i < m_heatSources.size(); ++i) {
            auto& src = m_heatSources[i];
            
            ImGui::PushID(static_cast<int>(i));
            
            // Source header
            const char* typeNames[] = { "Point", "Uniform", "Sun" };
            std::string label = typeNames[static_cast<int>(src.type)] + 
                                std::string(" #") + std::to_string(i);
            
            bool nodeOpen = ImGui::TreeNode(label.c_str());
            
            // Enable/disable checkbox on same line
            ImGui::SameLine(ImGui::GetWindowWidth() - 80);
            if (ImGui::Checkbox("##enabled", &src.enabled)) {
                sourcesChanged = true;
            }
            
            // Delete button
            ImGui::SameLine();
            if (ImGui::Button("X") && m_heatSources.size() > 1) {
                removeHeatSource(i);
                ImGui::PopID();
                break;
            }
            
            if (nodeOpen) {
                // Source type
                int typeIdx = static_cast<int>(src.type);
                if (ImGui::Combo("Type", &typeIdx, typeNames, 3)) {
                    src.type = static_cast<HeatSourceType>(typeIdx);
                    sourcesChanged = true;
                }
                
                // Position (normalized 0-1)
                float pos[2] = { src.position.x, src.position.y };
                if (ImGui::SliderFloat2("Position", pos, 0.0f, 1.0f, "%.2f")) {
                    src.position = glm::vec2(pos[0], pos[1]);
                    sourcesChanged = true;
                }
                
                // Intensity
                if (ImGui::SliderFloat("Intensity", &src.intensity, 0.0f, 500.0f, "%.1f")) {
                    sourcesChanged = true;
                }
                
                // Radius (for point/uniform sources)
                if (src.type != HeatSourceType::Sun) {
                    if (ImGui::SliderFloat("Radius", &src.radius, 0.01f, 0.5f, "%.3f")) {
                        sourcesChanged = true;
                    }
                }
                
                // Sun angle
                if (src.type == HeatSourceType::Sun) {
                    if (ImGui::SliderFloat("Elevation", &src.angle, 0.0f, 90.0f, "%.1f deg")) {
                        sourcesChanged = true;
                    }
                }
                
                ImGui::TreePop();
            }
            
            ImGui::PopID();
        }
        
        if (sourcesChanged) {
            updateHeatSources();
        }
    }
}

void App::renderRenderingPanel() {
    if (ImGui::CollapsingHeader("Rendering", ImGuiTreeNodeFlags_DefaultOpen)) {
        // Visualization mode
        const char* modeNames[] = { "Temperature", "Radiance", "IR Image" };
        int modeIdx = static_cast<int>(m_renderParams.mode);
        if (ImGui::Combo("Mode", &modeIdx, modeNames, 3)) {
            m_renderParams.mode = static_cast<VisualizationMode>(modeIdx);
        }
        
        // Color palette
        const char* paletteNames[] = { "Grayscale", "Ironbow", "Rainbow", "Plasma", "Hot" };
        int paletteIdx = static_cast<int>(m_renderParams.palette);
        if (ImGui::Combo("Palette", &paletteIdx, paletteNames, 5)) {
            m_renderParams.palette = static_cast<ColorPalette>(paletteIdx);
        }
        
        ImGui::Separator();
        
        // Auto range
        ImGui::Checkbox("Auto Range", &m_renderParams.autoRange);
        
        if (!m_renderParams.autoRange) {
            // Manual temperature range
            float minC = m_renderParams.tempMin - 273.15f;
            float maxC = m_renderParams.tempMax - 273.15f;
            
            if (ImGui::SliderFloat("Min (C)", &minC, -50.0f, 200.0f, "%.1f")) {
                m_renderParams.tempMin = minC + 273.15f;
            }
            if (ImGui::SliderFloat("Max (C)", &maxC, -50.0f, 200.0f, "%.1f")) {
                m_renderParams.tempMax = maxC + 273.15f;
            }
        }
        
        ImGui::Separator();
        
        // Emissivity
        ImGui::SliderFloat("Emissivity", &m_renderParams.globalEmissivity, 0.0f, 1.0f, "%.2f");
    }
}

void App::renderStatsPanel() {
    if (ImGui::CollapsingHeader("Statistics", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::Text("FPS: %.1f", m_appState.fps);
        ImGui::Text("Frame Time: %.2f ms", m_appState.frameTime);
        ImGui::Text("Sim Time: %.2f ms", m_appState.simulationTime);
        ImGui::Text("Render Time: %.2f ms", m_appState.renderTime);
        
        ImGui::Separator();
        
        ImGui::Text("Simulation Time: %.2f s", m_simParams.simulationTime);
        ImGui::Text("Grid: %d x %d (%d cells)", 
                    m_gridParams.width, m_gridParams.height,
                    m_gridParams.totalCells());
        
        ImGui::Separator();
        
        float minC = m_appState.minTemperature - 273.15f;
        float maxC = m_appState.maxTemperature - 273.15f;
        float avgC = m_appState.avgTemperature - 273.15f;
        
        ImGui::Text("Temperature (C):");
        ImGui::Text("  Min: %.1f", minC);
        ImGui::Text("  Max: %.1f", maxC);
        ImGui::Text("  Avg: %.1f", avgC);
    }
}

void App::renderHelpPanel() {
    if (ImGui::CollapsingHeader("Help")) {
        ImGui::TextWrapped(
            "GPU-Accelerated IR Simulation\n\n"
            "Keyboard Shortcuts:\n"
            "  Space - Pause/Resume\n"
            "  R - Reset simulation\n"
            "  H - Toggle UI\n"
            "  1/2/3 - Switch visualization mode\n"
            "  Esc - Exit\n\n"
            "Mouse:\n"
            "  Left Click - Add heat at position\n\n"
            "Physics:\n"
            "  Solves 2D heat equation using FDM\n"
            "  IR radiance via Stefan-Boltzmann law\n\n"
            "ECE 6360 - University of Houston"
        );
    }
}

void App::resetSimulation() {
    m_heatSolver.reset();
    m_simParams.simulationTime = 0.0f;
}

void App::resizeSimulation(int width, int height) {
    // Delete old texture
    m_renderer.deleteTexture(m_displayTexture);
    
    // Update grid params
    m_gridParams.width = width;
    m_gridParams.height = height;
    
    // Create new texture
    m_displayTexture = m_renderer.createTexture(width, height);
    
    // Resize host buffer
    m_hostImageBuffer.resize(width * height * 4);
    
    // Reinitialize CUDA components
    m_heatSolver.initialize(m_gridParams, m_simParams);
    m_irRenderer.initialize(width, height);
    
    // Update heat sources
    updateHeatSources();
    
    std::cout << "Resized simulation to " << width << " x " << height << std::endl;
}

void App::addHeatSource() {
    HeatSource src;
    src.position = glm::vec2(0.25f + 0.5f * (rand() / (float)RAND_MAX),
                             0.25f + 0.5f * (rand() / (float)RAND_MAX));
    src.intensity = 30.0f;
    src.radius = 0.05f;
    src.type = HeatSourceType::Point;
    src.enabled = true;
    
    m_heatSources.push_back(src);
    updateHeatSources();
}

void App::removeHeatSource(size_t index) {
    if (index < m_heatSources.size()) {
        m_heatSources.erase(m_heatSources.begin() + index);
        updateHeatSources();
    }
}

void App::updateHeatSources() {
    m_heatSolver.updateHeatSources(m_heatSources);
}

void App::onKeyPress(int key, int action) {
    if (action != GLFW_PRESS) return;
    
    switch (key) {
        case GLFW_KEY_ESCAPE:
            m_appState.isRunning = false;
            break;
            
        case GLFW_KEY_SPACE:
            m_appState.isPaused = !m_appState.isPaused;
            break;
            
        case GLFW_KEY_R:
            m_appState.needsReset = true;
            break;
            
        case GLFW_KEY_H:
            m_appState.showUI = !m_appState.showUI;
            break;
            
        case GLFW_KEY_1:
            m_renderParams.mode = VisualizationMode::Temperature;
            break;
            
        case GLFW_KEY_2:
            m_renderParams.mode = VisualizationMode::Radiance;
            break;
            
        case GLFW_KEY_3:
            m_renderParams.mode = VisualizationMode::IRImage;
            break;
    }
}

void App::onResize(int /*width*/, int /*height*/) {
    // Window resize handling - texture size stays the same
    // The fullscreen quad will scale appropriately
}

void App::onMouseClick(double x, double y, int button, int action) {
    // Check if ImGui wants the mouse
    ImGuiIO& io = ImGui::GetIO();
    if (io.WantCaptureMouse) return;
    
    if (button == GLFW_MOUSE_BUTTON_LEFT && action == GLFW_PRESS) {
        // Convert screen coordinates to normalized grid coordinates
        int winWidth = m_renderer.getWindowWidth();
        int winHeight = m_renderer.getWindowHeight();
        
        float nx = static_cast<float>(x) / static_cast<float>(winWidth);
        float ny = 1.0f - static_cast<float>(y) / static_cast<float>(winHeight);  // Flip Y
        
        // Add temporary heat at click position
        if (!m_heatSources.empty()) {
            m_heatSources[0].position = glm::vec2(nx, ny);
            updateHeatSources();
        }
    }
}

void App::updateTiming() {
    auto now = std::chrono::high_resolution_clock::now();
    
    // Frame time
    m_appState.frameTime = std::chrono::duration<float, std::milli>(
        now - m_lastFrameTime).count();
    m_lastFrameTime = now;
    
    // FPS calculation (updated every second)
    m_fpsFrameCount++;
    float fpsElapsed = std::chrono::duration<float>(now - m_fpsUpdateTime).count();
    
    if (fpsElapsed >= 1.0f) {
        m_appState.fps = static_cast<float>(m_fpsFrameCount) / fpsElapsed;
        m_fpsFrameCount = 0;
        m_fpsUpdateTime = now;
    }
}

} // namespace irsim

