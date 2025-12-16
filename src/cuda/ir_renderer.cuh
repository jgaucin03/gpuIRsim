#pragma once

/**
 * @file ir_renderer.cuh
 * @brief GPU-accelerated infrared (IR) radiance computation and image rendering
 * 
 * PURE CUDA - No OpenGL headers included here.
 * GL interop is handled in GLRenderer.cpp to avoid NVCC/Windows header conflicts.
 * 
 * Converts temperature fields to radiance values using the Stefan-Boltzmann law
 * and renders synthetic LWIR (Long-Wave Infrared) camera images to device buffers.
 */

#include "util/Types.hpp"
#include <cuda_runtime.h>

namespace irsim {
namespace cuda {

/**
 * @brief GPU-accelerated IR image renderer (CUDA-only, no GL)
 * 
 * Computes radiance from temperature and generates display-ready RGBA images
 * with false-color mapping. Output is written to device buffers that can be
 * copied to host or used with GL interop from C++ code.
 */
class IRRenderer {
public:
    IRRenderer();
    ~IRRenderer();
    
    // Non-copyable, movable
    IRRenderer(const IRRenderer&) = delete;
    IRRenderer& operator=(const IRRenderer&) = delete;
    IRRenderer(IRRenderer&& other) noexcept;
    IRRenderer& operator=(IRRenderer&& other) noexcept;
    
    /**
     * @brief Initialize renderer with given dimensions
     * @param width Image width in pixels
     * @param height Image height in pixels
     */
    void initialize(int width, int height);
    
    /**
     * @brief Compute radiance from temperature field
     * @param temperatureBuffer Device pointer to temperature data
     * @param params Rendering parameters
     */
    void computeRadiance(const float* temperatureBuffer, const RenderParams& params);
    
    /**
     * @brief Render temperature/radiance to RGBA image in device memory
     * @param temperatureBuffer Device pointer to temperature data
     * @param params Rendering parameters
     * 
     * After calling this, use getImageBuffer() to get the result.
     */
    void render(const float* temperatureBuffer, const RenderParams& params);
    
    /**
     * @brief Copy rendered image to host memory
     * @param hostBuffer Host buffer (must be width*height*4 bytes)
     */
    void copyImageToHost(unsigned char* hostBuffer) const;
    
    /**
     * @brief Auto-detect temperature range from data
     * @param temperatureBuffer Device pointer to temperature data
     * @param minTemp Output minimum temperature
     * @param maxTemp Output maximum temperature
     */
    void autoDetectRange(const float* temperatureBuffer, 
                         float& minTemp, float& maxTemp);
    
    /**
     * @brief Get the radiance buffer (device memory)
     */
    float* getRadianceBuffer() const { return m_radiance; }
    
    /**
     * @brief Get the RGBA image buffer (device memory)
     */
    unsigned char* getImageBuffer() const { return m_imageBuffer; }
    
    // Accessors
    int getWidth() const { return m_width; }
    int getHeight() const { return m_height; }
    bool isInitialized() const { return m_initialized; }

private:
    void allocateBuffers();
    void freeBuffers();
    
    // Device buffers
    float* m_radiance;                          // Computed radiance field
    unsigned char* m_imageBuffer;               // RGBA output buffer
    
    // Dimensions
    int m_width;
    int m_height;
    
    // State
    bool m_initialized;
    
    // CUDA execution config
    dim3 m_blockDim;
    dim3 m_gridDim;
};

// =============================================================================
// Kernel Launch Wrappers
// =============================================================================

/**
 * @brief Compute radiance using Stefan-Boltzmann law
 */
void launchComputeRadiance(
    const float* temperature,
    float* radiance,
    int width,
    int height,
    float emissivity
);

/**
 * @brief Render temperature/radiance to RGBA image with colormap
 */
void launchRenderImage(
    const float* data,
    unsigned char* output,
    int width,
    int height,
    float minVal,
    float maxVal,
    ColorPalette palette
);

} // namespace cuda
} // namespace irsim
