#pragma once

/**
 * @file heat_solver.cuh
 * @brief GPU-accelerated 2D heat equation solver using finite differences
 * 
 * Implements an explicit Forward Euler scheme for solving the heat equation:
 *   ∂T/∂t = α∇²T + Q
 * 
 * The solver uses shared memory tiling for efficient Laplacian computation
 * and supports multiple heat sources and boundary conditions.
 * 
 * Thread/Block Layout:
 *   - Block size: 16×16 threads (configurable via BLOCK_SIZE)
 *   - Grid size: ceil(width/16) × ceil(height/16)
 *   - Each thread processes one grid cell
 *   - Shared memory: (BLOCK_SIZE+2) × (BLOCK_SIZE+2) for halo regions
 * 
 * Memory Access Pattern:
 *   - Temperature field: Row-major layout for coalesced global memory access
 *   - Shared memory: Used for Laplacian stencil to reduce global memory traffic
 *   - Heat sources: Read from constant memory (small array)
 * 
 * Performance Characteristics:
 *   - Compute-bound for small grids (< 256×256)
 *   - Memory-bound for large grids (> 1024×1024)
 *   - Shared memory tiling provides ~2-3x speedup for Laplacian
 *   - Scales linearly with grid size (O(N) per timestep)
 */

#include "util/Types.hpp"
#include <cuda_runtime.h>
#include <vector>

namespace irsim {
namespace cuda {

// =============================================================================
// Configuration Constants
// =============================================================================

// Block size for 2D kernels (16×16 = 256 threads)
// This balances occupancy and shared memory usage
constexpr int BLOCK_SIZE = 16;

// Maximum number of heat sources (stored in constant memory)
constexpr int MAX_HEAT_SOURCES = 32;

// =============================================================================
// Heat Solver Class
// =============================================================================

/**
 * @brief GPU-accelerated 2D heat equation solver
 * 
 * Manages device memory for temperature fields and executes CUDA kernels
 * for finite difference time stepping.
 */
class HeatSolver {
public:
    HeatSolver();
    ~HeatSolver();
    
    // Non-copyable, movable
    HeatSolver(const HeatSolver&) = delete;
    HeatSolver& operator=(const HeatSolver&) = delete;
    HeatSolver(HeatSolver&& other) noexcept;
    HeatSolver& operator=(HeatSolver&& other) noexcept;
    
    /**
     * @brief Initialize the solver with given grid parameters
     * @param gridParams Grid dimensions and spacing
     * @param simParams Simulation parameters (dt, alpha, BCs)
     */
    void initialize(const GridParams& gridParams, const SimulationParams& simParams);
    
    /**
     * @brief Reset temperature field to ambient
     */
    void reset();
    
    /**
     * @brief Perform one or more simulation steps
     * @param numSteps Number of time steps to perform
     */
    void step(int numSteps = 1);
    
    /**
     * @brief Update simulation parameters (can be called each frame)
     * @param simParams New simulation parameters
     */
    void updateParams(const SimulationParams& simParams);
    
    /**
     * @brief Update heat sources
     * @param sources Vector of heat sources
     */
    void updateHeatSources(const std::vector<HeatSource>& sources);
    
    /**
     * @brief Get pointer to device temperature buffer (for rendering)
     * @return Device pointer to current temperature field
     */
    float* getTemperatureBuffer() const { return m_temperature; }
    
    /**
     * @brief Copy temperature field to host memory
     * @param hostBuffer Destination host buffer (must be pre-allocated)
     */
    void copyTemperatureToHost(float* hostBuffer) const;
    
    /**
     * @brief Get statistics about current temperature field
     * @param minTemp Output minimum temperature
     * @param maxTemp Output maximum temperature
     * @param avgTemp Output average temperature
     */
    void getTemperatureStats(float& minTemp, float& maxTemp, float& avgTemp);
    
    // Accessors
    int getWidth() const { return m_width; }
    int getHeight() const { return m_height; }
    int getTotalCells() const { return m_width * m_height; }
    bool isInitialized() const { return m_initialized; }

private:
    void allocateBuffers();
    void freeBuffers();
    void launchLaplacianKernel();
    void launchTimeStepKernel();
    void launchHeatSourcesKernel();
    void launchBoundaryKernel();
    
    // Device buffers
    float* m_temperature;       // Current temperature field
    float* m_temperatureNew;    // Next temperature field (ping-pong)
    float* m_laplacian;         // Laplacian ∇²T (computed separately)
    
    // Device-side parameters (constant memory managed internally)
    SimParamsGPU m_simParams;
    
    // Grid dimensions
    int m_width;
    int m_height;
    float m_dx;
    float m_dy;
    
    // Simulation state
    bool m_initialized;
    int m_numHeatSources;
    
    // CUDA execution configuration
    dim3 m_blockDim;
    dim3 m_gridDim;
};

// =============================================================================
// Kernel Launch Wrappers (for external use if needed)
// =============================================================================

/**
 * @brief Launch the Laplacian computation kernel
 * 
 * Computes ∇²T using a 5-point stencil with shared memory tiling.
 * 
 * @param temperature Input temperature field
 * @param laplacian Output Laplacian field
 * @param params Simulation parameters (on device or as struct)
 * @param gridDim CUDA grid dimensions
 * @param blockDim CUDA block dimensions
 */
void launchComputeLaplacian(
    const float* temperature,
    float* laplacian,
    const SimParamsGPU& params,
    dim3 gridDim,
    dim3 blockDim
);

/**
 * @brief Launch the time stepping kernel
 * 
 * Performs explicit Euler: T_new = T + dt * (alpha * ∇²T)
 */
void launchTimeStep(
    const float* temperature,
    const float* laplacian,
    float* temperatureNew,
    const SimParamsGPU& params,
    dim3 gridDim,
    dim3 blockDim
);

/**
 * @brief Launch the heat sources kernel
 * 
 * Adds heat source contributions to the temperature field.
 */
void launchApplyHeatSources(
    float* temperature,
    const HeatSourceGPU* sources,
    int numSources,
    const SimParamsGPU& params,
    dim3 gridDim,
    dim3 blockDim
);

/**
 * @brief Launch the boundary conditions kernel
 * 
 * Applies Dirichlet or Neumann boundary conditions.
 */
void launchApplyBoundaryConditions(
    float* temperature,
    const SimParamsGPU& params,
    dim3 gridDim,
    dim3 blockDim
);

} // namespace cuda
} // namespace irsim


