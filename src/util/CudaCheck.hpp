#pragma once

/**
 * @file CudaCheck.hpp
 * @brief CUDA error checking utilities and macros
 * 
 * Provides comprehensive error handling for CUDA API calls and kernel launches.
 * In debug mode, errors throw exceptions. In release mode, errors are logged
 * but may continue execution for non-fatal cases.
 */

#include <cuda_runtime.h>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>

namespace irsim {
namespace cuda {

/**
 * @brief Exception class for CUDA errors
 */
class CudaException : public std::runtime_error {
public:
    CudaException(const std::string& message, cudaError_t error, 
                  const char* file, int line)
        : std::runtime_error(formatMessage(message, error, file, line))
        , m_error(error)
        , m_file(file)
        , m_line(line) {}

    cudaError_t error() const noexcept { return m_error; }
    const char* file() const noexcept { return m_file; }
    int line() const noexcept { return m_line; }

private:
    static std::string formatMessage(const std::string& message, 
                                     cudaError_t error,
                                     const char* file, int line) {
        std::ostringstream oss;
        oss << "CUDA Error in " << file << ":" << line << "\n"
            << "  Message: " << message << "\n"
            << "  Error: " << cudaGetErrorName(error) << " - " 
            << cudaGetErrorString(error);
        return oss.str();
    }

    cudaError_t m_error;
    const char* m_file;
    int m_line;
};

/**
 * @brief Check CUDA API call result and throw on error
 * @param result The cudaError_t returned by a CUDA API call
 * @param message Optional context message
 * @param file Source file name (auto-filled by macro)
 * @param line Source line number (auto-filled by macro)
 */
inline void checkCuda(cudaError_t result, const char* message = "",
                      const char* file = __FILE__, int line = __LINE__) {
    if (result != cudaSuccess) {
        throw CudaException(message, result, file, line);
    }
}

/**
 * @brief Check for kernel launch errors
 * @param message Optional context message
 * @param file Source file name (auto-filled by macro)
 * @param line Source line number (auto-filled by macro)
 * 
 * This checks both the launch error and synchronizes to catch
 * execution errors. Use sparingly in performance-critical code.
 */
inline void checkKernel(const char* message = "",
                        const char* file = __FILE__, int line = __LINE__) {
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        throw CudaException(std::string("Kernel launch failed: ") + message, 
                           err, file, line);
    }
    
#ifdef _DEBUG
    // In debug mode, synchronize to catch execution errors immediately
    err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        throw CudaException(std::string("Kernel execution failed: ") + message,
                           err, file, line);
    }
#endif
}

/**
 * @brief Get device properties and print info
 * @param deviceId CUDA device ID (default 0)
 */
inline void printDeviceInfo(int deviceId = 0) {
    cudaDeviceProp props;
    cudaError_t err = cudaGetDeviceProperties(&props, deviceId);
    if (err != cudaSuccess) {
        std::cerr << "Failed to get device properties: " 
                  << cudaGetErrorString(err) << std::endl;
        return;
    }

    std::cout << "\n=== CUDA Device Information ===" << std::endl;
    std::cout << "Device " << deviceId << ": " << props.name << std::endl;
    std::cout << "  Compute Capability: " << props.major << "." << props.minor << std::endl;
    std::cout << "  Total Global Memory: " << (props.totalGlobalMem / (1024*1024)) << " MB" << std::endl;
    std::cout << "  Shared Memory/Block: " << props.sharedMemPerBlock << " bytes" << std::endl;
    std::cout << "  Registers/Block: " << props.regsPerBlock << std::endl;
    std::cout << "  Warp Size: " << props.warpSize << std::endl;
    std::cout << "  Max Threads/Block: " << props.maxThreadsPerBlock << std::endl;
    std::cout << "  Max Block Dimensions: [" 
              << props.maxThreadsDim[0] << ", "
              << props.maxThreadsDim[1] << ", "
              << props.maxThreadsDim[2] << "]" << std::endl;
    std::cout << "  Max Grid Dimensions: ["
              << props.maxGridSize[0] << ", "
              << props.maxGridSize[1] << ", "
              << props.maxGridSize[2] << "]" << std::endl;
    std::cout << "  Memory Bus Width: " << props.memoryBusWidth << " bits" << std::endl;
    std::cout << "================================\n" << std::endl;
}

/**
 * @brief RAII wrapper for CUDA memory allocation
 * @tparam T Element type
 */
template<typename T>
class DeviceBuffer {
public:
    DeviceBuffer() : m_ptr(nullptr), m_size(0) {}
    
    explicit DeviceBuffer(size_t count) : m_ptr(nullptr), m_size(count) {
        if (count > 0) {
            cudaError_t err = cudaMalloc(&m_ptr, count * sizeof(T));
            if (err != cudaSuccess) {
                throw CudaException("Failed to allocate device memory", 
                                   err, __FILE__, __LINE__);
            }
        }
    }
    
    ~DeviceBuffer() {
        if (m_ptr) {
            cudaFree(m_ptr);
        }
    }
    
    // Non-copyable
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    
    // Movable
    DeviceBuffer(DeviceBuffer&& other) noexcept 
        : m_ptr(other.m_ptr), m_size(other.m_size) {
        other.m_ptr = nullptr;
        other.m_size = 0;
    }
    
    DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
        if (this != &other) {
            if (m_ptr) cudaFree(m_ptr);
            m_ptr = other.m_ptr;
            m_size = other.m_size;
            other.m_ptr = nullptr;
            other.m_size = 0;
        }
        return *this;
    }
    
    T* get() noexcept { return m_ptr; }
    const T* get() const noexcept { return m_ptr; }
    size_t size() const noexcept { return m_size; }
    size_t bytes() const noexcept { return m_size * sizeof(T); }
    
    void copyFromHost(const T* hostPtr, size_t count) {
        if (count > m_size) {
            throw std::runtime_error("Copy size exceeds buffer size");
        }
        cudaError_t err = cudaMemcpy(m_ptr, hostPtr, count * sizeof(T), 
                                     cudaMemcpyHostToDevice);
        if (err != cudaSuccess) {
            throw CudaException("Failed to copy to device", err, __FILE__, __LINE__);
        }
    }
    
    void copyToHost(T* hostPtr, size_t count) const {
        if (count > m_size) {
            throw std::runtime_error("Copy size exceeds buffer size");
        }
        cudaError_t err = cudaMemcpy(hostPtr, m_ptr, count * sizeof(T),
                                     cudaMemcpyDeviceToHost);
        if (err != cudaSuccess) {
            throw CudaException("Failed to copy to host", err, __FILE__, __LINE__);
        }
    }
    
    void clear() {
        if (m_ptr && m_size > 0) {
            cudaError_t err = cudaMemset(m_ptr, 0, m_size * sizeof(T));
            if (err != cudaSuccess) {
                throw CudaException("Failed to clear device memory", 
                                   err, __FILE__, __LINE__);
            }
        }
    }
    
    void resize(size_t newCount) {
        if (newCount == m_size) return;
        
        if (m_ptr) {
            cudaFree(m_ptr);
            m_ptr = nullptr;
        }
        
        m_size = newCount;
        if (newCount > 0) {
            cudaError_t err = cudaMalloc(&m_ptr, newCount * sizeof(T));
            if (err != cudaSuccess) {
                m_size = 0;
                throw CudaException("Failed to allocate device memory",
                                   err, __FILE__, __LINE__);
            }
        }
    }

private:
    T* m_ptr;
    size_t m_size;
};

} // namespace cuda
} // namespace irsim

// =============================================================================
// Convenience Macros
// =============================================================================

/**
 * @brief Check CUDA API call with automatic file/line info
 * Usage: CUDA_CHECK(cudaMalloc(&ptr, size));
 */
#define CUDA_CHECK(call) \
    ::irsim::cuda::checkCuda((call), #call, __FILE__, __LINE__)

/**
 * @brief Check for kernel errors after launch
 * Usage: 
 *   myKernel<<<grid, block>>>(...);
 *   CUDA_CHECK_KERNEL("myKernel");
 */
#define CUDA_CHECK_KERNEL(name) \
    ::irsim::cuda::checkKernel(name, __FILE__, __LINE__)

/**
 * @brief Synchronize and check for errors (use sparingly)
 */
#define CUDA_SYNC_CHECK() \
    do { \
        cudaError_t err = cudaDeviceSynchronize(); \
        if (err != cudaSuccess) { \
            throw ::irsim::cuda::CudaException("Synchronization failed", \
                                      err, __FILE__, __LINE__); \
        } \
    } while(0)
