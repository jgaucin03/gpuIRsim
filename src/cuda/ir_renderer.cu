/**
 * @file ir_renderer.cu
 * @brief CUDA implementation of IR radiance computation and image rendering
 * 
 * PURE CUDA - No OpenGL headers. GL interop is handled in GLRenderer.cpp.
 * 
 * This file implements the second stage of the IR simulation pipeline:
 * converting temperature fields to radiance values and rendering false-color
 * thermal images to device memory buffers.
 */

#include "ir_renderer.cuh"
#include "util/CudaCheck.hpp"

#include <cuda_runtime.h>
#include <device_launch_parameters.h>

#include <cfloat>
#include <cmath>

namespace irsim {
namespace cuda {

// =============================================================================
// Device Constants
// =============================================================================

// Stefan-Boltzmann constant (W/m²K⁴)
__constant__ float c_stefanBoltzmann = 5.670374419e-8f;

// =============================================================================
// Device Helper Functions: Color Palette Lookups
// =============================================================================

/**
 * @brief Convert normalized value [0,1] to grayscale RGBA
 */
__device__ __forceinline__ uchar4 grayscaleColor(float t) {
    unsigned char v = static_cast<unsigned char>(t * 255.0f);
    return make_uchar4(v, v, v, 255);
}

/**
 * @brief Convert normalized value [0,1] to ironbow palette RGBA
 * 
 * Ironbow: Classic thermal imaging palette
 * Black -> Blue -> Purple -> Red -> Orange -> Yellow -> White
 */
__device__ __forceinline__ uchar4 ironbowColor(float t) {
    float r, g, b;
    
    if (t < 0.25f) {
        float s = t / 0.25f;
        r = 0.0f;
        g = 0.0f;
        b = s;
    } else if (t < 0.5f) {
        float s = (t - 0.25f) / 0.25f;
        r = s;
        g = 0.0f;
        b = 1.0f;
    } else if (t < 0.75f) {
        float s = (t - 0.5f) / 0.25f;
        r = 1.0f;
        g = s;
        b = 1.0f - s;
    } else {
        float s = (t - 0.75f) / 0.25f;
        r = 1.0f;
        g = 1.0f;
        b = s;
    }
    
    return make_uchar4(
        static_cast<unsigned char>(r * 255.0f),
        static_cast<unsigned char>(g * 255.0f),
        static_cast<unsigned char>(b * 255.0f),
        255
    );
}

/**
 * @brief Convert normalized value [0,1] to rainbow (HSV) palette RGBA
 */
__device__ __forceinline__ uchar4 rainbowColor(float t) {
    float h = (1.0f - t) * 240.0f / 60.0f;
    float s = 1.0f;
    float v = 1.0f;
    
    int i = static_cast<int>(h);
    float f = h - i;
    float p = v * (1.0f - s);
    float q = v * (1.0f - s * f);
    float tt = v * (1.0f - s * (1.0f - f));
    
    float r, g, b;
    switch (i) {
        case 0: r = v; g = tt; b = p; break;
        case 1: r = q; g = v; b = p; break;
        case 2: r = p; g = v; b = tt; break;
        case 3: r = p; g = q; b = v; break;
        case 4: r = tt; g = p; b = v; break;
        default: r = v; g = p; b = q; break;
    }
    
    return make_uchar4(
        static_cast<unsigned char>(r * 255.0f),
        static_cast<unsigned char>(g * 255.0f),
        static_cast<unsigned char>(b * 255.0f),
        255
    );
}

/**
 * @brief Convert normalized value [0,1] to plasma palette RGBA
 */
__device__ __forceinline__ uchar4 plasmaColor(float t) {
    float r = fminf(1.0f, fmaxf(0.0f, 
        0.050f + 2.74f * t - 3.76f * t * t + 2.08f * t * t * t));
    float g = fminf(1.0f, fmaxf(0.0f,
        0.029f + 0.24f * t + 2.48f * t * t - 2.73f * t * t * t));
    float b = fminf(1.0f, fmaxf(0.0f,
        0.533f + 1.56f * t - 4.33f * t * t + 3.15f * t * t * t));
    
    return make_uchar4(
        static_cast<unsigned char>(r * 255.0f),
        static_cast<unsigned char>(g * 255.0f),
        static_cast<unsigned char>(b * 255.0f),
        255
    );
}

/**
 * @brief Convert normalized value [0,1] to hot palette RGBA
 */
__device__ __forceinline__ uchar4 hotColor(float t) {
    float r, g, b;
    
    if (t < 0.33f) {
        r = t / 0.33f;
        g = 0.0f;
        b = 0.0f;
    } else if (t < 0.67f) {
        r = 1.0f;
        g = (t - 0.33f) / 0.34f;
        b = 0.0f;
    } else {
        r = 1.0f;
        g = 1.0f;
        b = (t - 0.67f) / 0.33f;
    }
    
    return make_uchar4(
        static_cast<unsigned char>(r * 255.0f),
        static_cast<unsigned char>(g * 255.0f),
        static_cast<unsigned char>(b * 255.0f),
        255
    );
}

/**
 * @brief Apply colormap based on palette selection
 */
__device__ __forceinline__ uchar4 applyColormap(float t, uint32_t palette) {
    t = fmaxf(0.0f, fminf(1.0f, t));
    
    switch (palette) {
        case static_cast<uint32_t>(ColorPalette::Grayscale):
            return grayscaleColor(t);
        case static_cast<uint32_t>(ColorPalette::Ironbow):
            return ironbowColor(t);
        case static_cast<uint32_t>(ColorPalette::Rainbow):
            return rainbowColor(t);
        case static_cast<uint32_t>(ColorPalette::Plasma):
            return plasmaColor(t);
        case static_cast<uint32_t>(ColorPalette::Hot):
            return hotColor(t);
        default:
            return ironbowColor(t);
    }
}

// =============================================================================
// KERNEL: Compute Radiance (Stefan-Boltzmann Law)
// =============================================================================

__global__ void computeRadianceKernel(
    const float* __restrict__ temperature,
    float* __restrict__ radiance,
    int width,
    int height,
    float emissivity
) {
    const int totalCells = width * height;
    
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x;
         idx < totalCells;
         idx += blockDim.x * gridDim.x) {
        
        float T = temperature[idx];
        float T2 = T * T;
        float T4 = T2 * T2;
        float M = emissivity * c_stefanBoltzmann * T4;
        
        radiance[idx] = M;
    }
}

// =============================================================================
// KERNEL: Render Image with Colormap
// =============================================================================

__global__ void renderImageKernel(
    const float* __restrict__ data,
    unsigned char* __restrict__ output,
    int width,
    int height,
    float minVal,
    float maxVal,
    uint32_t palette,
    uint32_t mode,
    float emissivity
) {
    const int gx = blockIdx.x * blockDim.x + threadIdx.x;
    const int gy = blockIdx.y * blockDim.y + threadIdx.y;
    
    if (gx >= width || gy >= height) return;
    
    const int idx = gy * width + gx;
    const int outIdx = idx * 4;
    
    float val = data[idx];
    
    // Apply mode-specific transformation
    if (mode == static_cast<uint32_t>(VisualizationMode::Radiance) ||
        mode == static_cast<uint32_t>(VisualizationMode::IRImage)) {
        float T2 = val * val;
        float T4 = T2 * T2;
        val = emissivity * c_stefanBoltzmann * T4;
        
        if (mode == static_cast<uint32_t>(VisualizationMode::IRImage)) {
            val = logf(1.0f + val * 0.01f);
        }
    }
    
    // Normalize to [0, 1]
    float range = maxVal - minVal;
    float t = (range > 1e-6f) ? (val - minVal) / range : 0.5f;
    
    // Apply colormap
    uchar4 color = applyColormap(t, palette);
    
    // Write RGBA output
    output[outIdx + 0] = color.x;
    output[outIdx + 1] = color.y;
    output[outIdx + 2] = color.z;
    output[outIdx + 3] = color.w;
}

// =============================================================================
// KERNEL: Compute Min/Max for Auto Range
// =============================================================================

__global__ void minMaxReductionKernel(
    const float* __restrict__ data,
    int totalCells,
    float* __restrict__ minVal,
    float* __restrict__ maxVal
) {
    __shared__ float s_min[256];
    __shared__ float s_max[256];
    
    float localMin = FLT_MAX;
    float localMax = -FLT_MAX;
    
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x;
         idx < totalCells;
         idx += blockDim.x * gridDim.x) {
        float val = data[idx];
        localMin = fminf(localMin, val);
        localMax = fmaxf(localMax, val);
    }
    
    s_min[threadIdx.x] = localMin;
    s_max[threadIdx.x] = localMax;
    __syncthreads();
    
    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            s_min[threadIdx.x] = fminf(s_min[threadIdx.x], s_min[threadIdx.x + s]);
            s_max[threadIdx.x] = fmaxf(s_max[threadIdx.x], s_max[threadIdx.x + s]);
        }
        __syncthreads();
    }
    
    if (threadIdx.x == 0) {
        atomicMin(reinterpret_cast<int*>(minVal), __float_as_int(s_min[0]));
        atomicMax(reinterpret_cast<int*>(maxVal), __float_as_int(s_max[0]));
    }
}

// =============================================================================
// IRRenderer Class Implementation
// =============================================================================

IRRenderer::IRRenderer()
    : m_radiance(nullptr)
    , m_imageBuffer(nullptr)
    , m_width(0)
    , m_height(0)
    , m_initialized(false)
    , m_blockDim(16, 16, 1)
    , m_gridDim(1, 1, 1)
{
}

IRRenderer::~IRRenderer() {
    freeBuffers();
}

IRRenderer::IRRenderer(IRRenderer&& other) noexcept
    : m_radiance(other.m_radiance)
    , m_imageBuffer(other.m_imageBuffer)
    , m_width(other.m_width)
    , m_height(other.m_height)
    , m_initialized(other.m_initialized)
    , m_blockDim(other.m_blockDim)
    , m_gridDim(other.m_gridDim)
{
    other.m_radiance = nullptr;
    other.m_imageBuffer = nullptr;
    other.m_initialized = false;
}

IRRenderer& IRRenderer::operator=(IRRenderer&& other) noexcept {
    if (this != &other) {
        freeBuffers();
        
        m_radiance = other.m_radiance;
        m_imageBuffer = other.m_imageBuffer;
        m_width = other.m_width;
        m_height = other.m_height;
        m_initialized = other.m_initialized;
        m_blockDim = other.m_blockDim;
        m_gridDim = other.m_gridDim;
        
        other.m_radiance = nullptr;
        other.m_imageBuffer = nullptr;
        other.m_initialized = false;
    }
    return *this;
}

void IRRenderer::initialize(int width, int height) {
    if (m_initialized && m_width == width && m_height == height) {
        return;
    }
    
    freeBuffers();
    
    m_width = width;
    m_height = height;
    
    m_gridDim.x = (m_width + m_blockDim.x - 1) / m_blockDim.x;
    m_gridDim.y = (m_height + m_blockDim.y - 1) / m_blockDim.y;
    m_gridDim.z = 1;
    
    allocateBuffers();
    
    m_initialized = true;
}

void IRRenderer::allocateBuffers() {
    size_t floatBytes = m_width * m_height * sizeof(float);
    size_t rgbaBytes = m_width * m_height * 4 * sizeof(unsigned char);
    
    CUDA_CHECK(cudaMalloc(&m_radiance, floatBytes));
    CUDA_CHECK(cudaMalloc(&m_imageBuffer, rgbaBytes));
    
    CUDA_CHECK(cudaMemset(m_radiance, 0, floatBytes));
    CUDA_CHECK(cudaMemset(m_imageBuffer, 0, rgbaBytes));
}

void IRRenderer::freeBuffers() {
    if (m_radiance) {
        cudaFree(m_radiance);
        m_radiance = nullptr;
    }
    if (m_imageBuffer) {
        cudaFree(m_imageBuffer);
        m_imageBuffer = nullptr;
    }
}

void IRRenderer::computeRadiance(const float* temperatureBuffer, 
                                  const RenderParams& params) {
    if (!m_initialized) return;
    
    int totalCells = m_width * m_height;
    int blocks = (totalCells + 256 - 1) / 256;
    
    computeRadianceKernel<<<blocks, 256>>>(
        temperatureBuffer,
        m_radiance,
        m_width,
        m_height,
        params.globalEmissivity
    );
    CUDA_CHECK_KERNEL("computeRadianceKernel");
}

void IRRenderer::render(const float* temperatureBuffer, const RenderParams& params) {
    if (!m_initialized) return;
    
    // Determine value range
    float minVal = params.tempMin;
    float maxVal = params.tempMax;
    
    if (params.autoRange) {
        autoDetectRange(temperatureBuffer, minVal, maxVal);
        
        // For radiance/IR modes, convert temp range to appropriate range
        if (params.mode == VisualizationMode::Radiance ||
            params.mode == VisualizationMode::IRImage) {
            float T2_min = minVal * minVal;
            float T2_max = maxVal * maxVal;
            minVal = params.globalEmissivity * constants::STEFAN_BOLTZMANN * T2_min * T2_min;
            maxVal = params.globalEmissivity * constants::STEFAN_BOLTZMANN * T2_max * T2_max;
            
            if (params.mode == VisualizationMode::IRImage) {
                minVal = logf(1.0f + minVal * 0.01f);
                maxVal = logf(1.0f + maxVal * 0.01f);
            }
        }
    }
    
    // Launch render kernel
    renderImageKernel<<<m_gridDim, m_blockDim>>>(
        temperatureBuffer,
        m_imageBuffer,
        m_width,
        m_height,
        minVal,
        maxVal,
        static_cast<uint32_t>(params.palette),
        static_cast<uint32_t>(params.mode),
        params.globalEmissivity
    );
    CUDA_CHECK_KERNEL("renderImageKernel");
}

void IRRenderer::copyImageToHost(unsigned char* hostBuffer) const {
    if (!m_initialized || !hostBuffer) return;
    
    size_t bytes = m_width * m_height * 4 * sizeof(unsigned char);
    CUDA_CHECK(cudaMemcpy(hostBuffer, m_imageBuffer, bytes, cudaMemcpyDeviceToHost));
}

void IRRenderer::autoDetectRange(const float* temperatureBuffer,
                                  float& minTemp, float& maxTemp) {
    if (!m_initialized) {
        minTemp = 280.0f;
        maxTemp = 320.0f;
        return;
    }
    
    float* d_min;
    float* d_max;
    CUDA_CHECK(cudaMalloc(&d_min, sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_max, sizeof(float)));
    
    float initMin = FLT_MAX;
    float initMax = -FLT_MAX;
    CUDA_CHECK(cudaMemcpy(d_min, &initMin, sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_max, &initMax, sizeof(float), cudaMemcpyHostToDevice));
    
    int totalCells = m_width * m_height;
    int blocks = (totalCells + 256 - 1) / 256;
    
    minMaxReductionKernel<<<blocks, 256>>>(
        temperatureBuffer, totalCells, d_min, d_max
    );
    CUDA_CHECK_KERNEL("minMaxReductionKernel");
    
    CUDA_CHECK(cudaMemcpy(&minTemp, d_min, sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&maxTemp, d_max, sizeof(float), cudaMemcpyDeviceToHost));
    
    float range = maxTemp - minTemp;
    minTemp -= range * 0.05f;
    maxTemp += range * 0.05f;
    
    cudaFree(d_min);
    cudaFree(d_max);
}

// =============================================================================
// Standalone Kernel Launch Wrappers
// =============================================================================

void launchComputeRadiance(
    const float* temperature,
    float* radiance,
    int width,
    int height,
    float emissivity
) {
    int totalCells = width * height;
    int blocks = (totalCells + 256 - 1) / 256;
    
    computeRadianceKernel<<<blocks, 256>>>(
        temperature, radiance, width, height, emissivity
    );
    CUDA_CHECK_KERNEL("computeRadianceKernel");
}

void launchRenderImage(
    const float* data,
    unsigned char* output,
    int width,
    int height,
    float minVal,
    float maxVal,
    ColorPalette palette
) {
    dim3 blockDim(16, 16);
    dim3 gridDim((width + 15) / 16, (height + 15) / 16);
    
    renderImageKernel<<<gridDim, blockDim>>>(
        data, output, width, height, minVal, maxVal,
        static_cast<uint32_t>(palette),
        static_cast<uint32_t>(VisualizationMode::Temperature),
        0.95f
    );
    CUDA_CHECK_KERNEL("renderImageKernel");
}

} // namespace cuda
} // namespace irsim
