#pragma once

/**
 * @file Types.hpp
 * @brief Common type definitions for the GPU IR simulation
 * 
 * Defines simulation parameters, heat sources, materials, and
 * visualization settings used throughout the application.
 */

#include <glm/glm.hpp>
#include <glm/gtc/constants.hpp>
#include <cstdint>
#include <vector>

namespace irsim {

// =============================================================================
// Physical Constants
// =============================================================================

namespace constants {
    // Stefan-Boltzmann constant (W/m²K⁴)
    constexpr float STEFAN_BOLTZMANN = 5.670374419e-8f;
    
    // Planck constant (J·s)
    constexpr float PLANCK = 6.62607015e-34f;
    
    // Speed of light (m/s)
    constexpr float SPEED_OF_LIGHT = 299792458.0f;
    
    // Boltzmann constant (J/K)
    constexpr float BOLTZMANN = 1.380649e-23f;
    
    // LWIR band limits (meters)
    constexpr float LWIR_LAMBDA_MIN = 8.0e-6f;   // 8 μm
    constexpr float LWIR_LAMBDA_MAX = 14.0e-6f;  // 14 μm
    
    // Absolute zero offset for Celsius
    constexpr float KELVIN_OFFSET = 273.15f;
    
    // Default ambient temperature (K) - roughly room temperature
    constexpr float DEFAULT_AMBIENT_TEMP = 293.15f;  // 20°C
}

// =============================================================================
// Enumerations
// =============================================================================

/**
 * @brief Type of heat source
 */
enum class HeatSourceType : uint32_t {
    Point,      // Point source with Gaussian falloff
    Uniform,    // Uniform heat over a region
    Sun         // Directional sun-like source (global)
};

/**
 * @brief Boundary condition type
 */
enum class BoundaryCondition : uint32_t {
    Dirichlet,  // Fixed temperature
    Neumann,    // Fixed heat flux (insulated if flux = 0)
    Periodic    // Wrap-around (for academic interest)
};

/**
 * @brief Visualization mode
 */
enum class VisualizationMode : uint32_t {
    Temperature,    // Raw temperature field
    Radiance,       // Stefan-Boltzmann radiance
    IRImage         // Simulated LWIR camera output
};

/**
 * @brief Color palette for visualization
 */
enum class ColorPalette : uint32_t {
    Grayscale,  // Black to white
    Ironbow,    // Classic thermal camera palette
    Rainbow,    // Full spectrum
    Plasma,     // Perceptually uniform (like matplotlib)
    Hot         // Black-red-yellow-white
};

// =============================================================================
// Structures
// =============================================================================

/**
 * @brief Heat source definition
 * 
 * Represents a localized or global heat source. Point sources have
 * Gaussian falloff controlled by radius. Sun sources apply uniform
 * heating based on a direction vector.
 */
struct HeatSource {
    glm::vec2 position{0.5f, 0.5f};  // Normalized [0,1] coordinates
    float intensity{100.0f};          // Heat input (K/s or W/m² depending on type)
    float radius{0.05f};              // Gaussian radius for point sources
    HeatSourceType type{HeatSourceType::Point};
    bool enabled{true};
    
    // For sun-type sources
    glm::vec2 direction{0.0f, -1.0f}; // Direction sun is facing (normalized)
    float angle{45.0f};               // Sun elevation angle (degrees)
};

/**
 * @brief Material properties for IR rendering
 */
struct Material {
    float emissivity{0.95f};          // Surface emissivity [0,1]
    float thermalConductivity{1.0f};  // Thermal diffusivity modifier
    float heatCapacity{1.0f};         // Specific heat capacity modifier
    glm::vec3 color{0.5f};            // Visual color (for reference)
    
    // Precomputed: effective thermal diffusivity = conductivity / (density * capacity)
    float diffusivity() const { return thermalConductivity / heatCapacity; }
};

/**
 * @brief Simulation grid parameters
 * 
 * Defines the computational domain and discretization.
 */
struct GridParams {
    int width{512};                   // Grid width in cells
    int height{512};                  // Grid height in cells
    float dx{1.0f};                   // Spatial step in x (meters)
    float dy{1.0f};                   // Spatial step in y (meters)
    
    // For 3D extension (compile-time flag)
#ifdef ENABLE_3D_SOLVER
    int depth{1};                     // Grid depth in cells
    float dz{1.0f};                   // Spatial step in z
#endif
    
    int totalCells() const { 
#ifdef ENABLE_3D_SOLVER
        return width * height * depth;
#else
        return width * height; 
#endif
    }
    
    // Index flattening (row-major order)
    int index(int x, int y) const { return y * width + x; }
    
#ifdef ENABLE_3D_SOLVER
    int index(int x, int y, int z) const { 
        return z * width * height + y * width + x; 
    }
#endif
};

/**
 * @brief Main simulation parameters
 */
struct SimulationParams {
    // Time integration
    float dt{0.01f};                  // Time step (seconds)
    float alpha{0.1f};                // Thermal diffusivity (m²/s)
    int stepsPerFrame{1};             // Simulation steps per render frame
    float simulationTime{0.0f};       // Accumulated simulation time
    
    // Boundary conditions
    BoundaryCondition bcLeft{BoundaryCondition::Dirichlet};
    BoundaryCondition bcRight{BoundaryCondition::Dirichlet};
    BoundaryCondition bcTop{BoundaryCondition::Dirichlet};
    BoundaryCondition bcBottom{BoundaryCondition::Dirichlet};
    
    float bcTemperature{constants::DEFAULT_AMBIENT_TEMP};  // Fixed BC temperature
    float bcFlux{0.0f};                                     // Neumann BC flux
    
    // Initial conditions
    float ambientTemperature{constants::DEFAULT_AMBIENT_TEMP};
    
    // Stability limit for explicit Euler (2D): dt <= dx² / (4 * alpha)
    float maxStableTimestep(const GridParams& grid) const {
        float minDx = std::min(grid.dx, grid.dy);
        return (minDx * minDx) / (4.0f * alpha);
    }
    
    bool isStable(const GridParams& grid) const {
        return dt <= maxStableTimestep(grid);
    }
};

/**
 * @brief IR rendering parameters
 */
struct RenderParams {
    VisualizationMode mode{VisualizationMode::Temperature};
    ColorPalette palette{ColorPalette::Ironbow};
    
    // Temperature range for visualization
    float tempMin{280.0f};            // Minimum display temp (K)
    float tempMax{350.0f};            // Maximum display temp (K)
    bool autoRange{true};             // Auto-adjust range to data
    
    // Global emissivity override (if not using material map)
    float globalEmissivity{0.95f};
    bool useMaterialMap{false};
    
    // Camera simulation
    float cameraNoise{0.01f};         // Simulated sensor noise
    float cameraGamma{1.0f};          // Gamma correction
    bool applyNoise{false};
};

/**
 * @brief Application state
 */
struct AppState {
    bool isRunning{true};
    bool isPaused{false};
    bool needsReset{false};
    bool showUI{true};
    bool showStats{true};
    
    // Performance metrics
    float frameTime{0.0f};
    float simulationTime{0.0f};
    float renderTime{0.0f};
    int frameCount{0};
    float fps{0.0f};
    
    // Current values (for display)
    float minTemperature{0.0f};
    float maxTemperature{0.0f};
    float avgTemperature{0.0f};
};

// =============================================================================
// GPU-Compatible Structures (Plain Old Data)
// =============================================================================

/**
 * @brief POD version of HeatSource for GPU transfer
 */
struct alignas(16) HeatSourceGPU {
    float posX, posY;
    float intensity;
    float radius;
    float dirX, dirY;
    float angle;
    uint32_t type;
    uint32_t enabled;
    uint32_t _pad[3];  // Pad to 64 bytes for alignment
};

/**
 * @brief POD version of simulation parameters for GPU
 */
struct alignas(16) SimParamsGPU {
    int width;
    int height;
    float dx;
    float dy;
    float dt;
    float alpha;
    float ambientTemp;
    float bcTemp;
    float bcFlux;
    uint32_t bcLeft;
    uint32_t bcRight;
    uint32_t bcTop;
    uint32_t bcBottom;
    uint32_t _pad[3];
};

/**
 * @brief POD version of render parameters for GPU
 */
struct alignas(16) RenderParamsGPU {
    float tempMin;
    float tempMax;
    float emissivity;
    float cameraNoise;
    float cameraGamma;
    uint32_t mode;
    uint32_t palette;
    uint32_t applyNoise;
};

// =============================================================================
// Conversion Utilities
// =============================================================================

inline HeatSourceGPU toGPU(const HeatSource& src) {
    HeatSourceGPU gpu{};
    gpu.posX = src.position.x;
    gpu.posY = src.position.y;
    gpu.intensity = src.intensity;
    gpu.radius = src.radius;
    gpu.dirX = src.direction.x;
    gpu.dirY = src.direction.y;
    gpu.angle = src.angle;
    gpu.type = static_cast<uint32_t>(src.type);
    gpu.enabled = src.enabled ? 1u : 0u;
    return gpu;
}

inline SimParamsGPU toGPU(const SimulationParams& sim, const GridParams& grid) {
    SimParamsGPU gpu{};
    gpu.width = grid.width;
    gpu.height = grid.height;
    gpu.dx = grid.dx;
    gpu.dy = grid.dy;
    gpu.dt = sim.dt;
    gpu.alpha = sim.alpha;
    gpu.ambientTemp = sim.ambientTemperature;
    gpu.bcTemp = sim.bcTemperature;
    gpu.bcFlux = sim.bcFlux;
    gpu.bcLeft = static_cast<uint32_t>(sim.bcLeft);
    gpu.bcRight = static_cast<uint32_t>(sim.bcRight);
    gpu.bcTop = static_cast<uint32_t>(sim.bcTop);
    gpu.bcBottom = static_cast<uint32_t>(sim.bcBottom);
    return gpu;
}

inline RenderParamsGPU toGPU(const RenderParams& rp) {
    RenderParamsGPU gpu{};
    gpu.tempMin = rp.tempMin;
    gpu.tempMax = rp.tempMax;
    gpu.emissivity = rp.globalEmissivity;
    gpu.cameraNoise = rp.cameraNoise;
    gpu.cameraGamma = rp.cameraGamma;
    gpu.mode = static_cast<uint32_t>(rp.mode);
    gpu.palette = static_cast<uint32_t>(rp.palette);
    gpu.applyNoise = rp.applyNoise ? 1u : 0u;
    return gpu;
}

} // namespace irsim


