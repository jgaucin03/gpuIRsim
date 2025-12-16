# GPU-Accelerated Infrared Image Synthesis Pipeline

**ECE 6360: Parallel Algorithms for GPUs and Heterogeneous Systems**  
**University of Houston — Fall 2025**

---

## Overview

This project implements a **GPU-accelerated physics-based infrared (IR) image synthesis pipeline** consisting of two major stages:

1. **Thermal Simulation** — Solves the 2D heat equation using finite difference methods (FDM) on a structured grid
2. **Infrared Rendering** — Converts temperature fields to radiance using the Stefan-Boltzmann law and renders synthetic LWIR camera images

The entire computational pipeline runs on the GPU using custom CUDA kernels, with real-time visualization through OpenGL and an interactive ImGui interface.

---

## Features

### Thermal Simulation (Stage 1)
- 2D structured grid finite difference solver
- Explicit Forward Euler time integration
- Support for:
  - **Dirichlet boundary conditions** (fixed temperature)
  - **Neumann boundary conditions** (fixed heat flux)
  - **Multiple localized heat sources** (point and Gaussian)
  - **Global sun-like heat source** (directional irradiance)
- GPU-optimized with shared memory tiling

### Infrared Rendering (Stage 2)
- Temperature → Radiance conversion via Stefan-Boltzmann law
- Per-material emissivity support
- Synthetic LWIR camera simulation (8-14 μm band)
- GPU-accelerated radiance computation
- Color mapping with customizable palettes (grayscale, ironbow, rainbow)

### Interactive Application
- Real-time ImGui controls for:
  - Time step size (dt)
  - Heat source intensity and position
  - Material emissivity
  - Visualization mode toggle (Temperature / Radiance / IR Image)
  - Simulation play/pause/reset
  - Grid resolution adjustment
- OpenGL-based rendering with CUDA-OpenGL interop

---

## Technical Architecture

### CUDA Kernel Design

The simulation uses **multiple specialized CUDA kernels** for clean separation of concerns:

| Kernel | Purpose | Optimization |
|--------|---------|--------------|
| `computeLaplacianKernel` | Computes spatial derivatives | Shared memory tiling |
| `timeStepKernel` | Explicit Euler integration | Grid-stride loops |
| `applyHeatSourcesKernel` | Adds heat source contributions | Coalesced memory access |
| `applyBoundaryConditionsKernel` | Enforces BC on boundaries | Minimal divergence |
| `computeRadianceKernel` | Stefan-Boltzmann conversion | Fused with colormap |
| `renderIRImageKernel` | Generates final LWIR image | Direct surface write |

### Memory Layout

- **Temperature field**: 2D array in row-major order for coalesced access
- **Material properties**: Packed struct array for cache efficiency
- **Radiance output**: Separate buffer for rendering pipeline
- **CUDA-OpenGL interop**: Zero-copy texture updates via `cudaGraphicsResource`

### Thread/Block Configuration

```
Block size: 16×16 threads (256 threads per block)
Grid size: ceil(width/16) × ceil(height/16)
```

This configuration balances occupancy and shared memory usage for typical GPU architectures (Turing/Ampere/Ada).

---

## Performance Characteristics

### Scaling Analysis

| Grid Resolution | Cells | Expected FPS (RTX 3080) | Memory |
|-----------------|-------|-------------------------|--------|
| 256×256 | 65K | ~1000+ | ~1 MB |
| 512×512 | 262K | ~500 | ~4 MB |
| 1024×1024 | 1M | ~150 | ~16 MB |
| 2048×2048 | 4M | ~40 | ~64 MB |

### Bottleneck Analysis

1. **Compute-bound regime** (small grids): Kernel launch overhead dominates
2. **Memory-bound regime** (large grids): Global memory bandwidth limits performance
3. **Shared memory tiling** provides ~2-3x speedup for Laplacian computation by reducing redundant global memory loads at halo regions

### Memory Bandwidth

The heat solver performs:
- 5 reads per cell (center + 4 neighbors) for Laplacian
- 2 writes per cell (new temperature, radiance)

With shared memory tiling, effective reads reduce to ~1.5 per cell (accounting for halo reuse).

---

## Building the Project

### Prerequisites

- **CMake** >= 3.25
- **CUDA Toolkit** >= 12.0
- **vcpkg** (for dependency management)
- **C++20 compatible compiler**:
  - GCC >= 11 (Linux)
  - MSVC >= 2022 (Windows)

### Linux Build (Primary Target)

```bash
# Clone and setup vcpkg if not already installed
git clone https://github.com/microsoft/vcpkg.git
cd vcpkg && ./bootstrap-vcpkg.sh
export VCPKG_ROOT=$(pwd)
cd ..

# Clone project
git clone <repository-url> gpu-ir-sim
cd gpu-ir-sim

# Configure with CMake
cmake -B build -S . \
    -DCMAKE_TOOLCHAIN_FILE=$VCPKG_ROOT/scripts/buildsystems/vcpkg.cmake \
    -DCMAKE_BUILD_TYPE=Release

# Build
cmake --build build -j$(nproc)

# Run
./build/gpu-ir-sim
```

### Windows Build

```powershell
# Assuming vcpkg is installed at C:\vcpkg
cmake -B build -S . `
    -DCMAKE_TOOLCHAIN_FILE=C:\vcpkg\scripts\buildsystems\vcpkg.cmake `
    -DCMAKE_BUILD_TYPE=Release

cmake --build build --config Release

.\build\Release\gpu-ir-sim.exe
```

### CUDA Architecture

By default, the project targets SM 75/86/89 (Turing/Ampere/Ada). Modify `CMAKE_CUDA_ARCHITECTURES` for your hardware:

```bash
cmake -B build -S . -DCMAKE_CUDA_ARCHITECTURES="86"  # RTX 30-series only
```

---

## Usage

### Controls

| Key/Action | Function |
|------------|----------|
| **Space** | Pause/Resume simulation |
| **R** | Reset simulation |
| **Mouse Drag** | Pan view |
| **Scroll** | Zoom |
| **1/2/3** | Switch visualization mode |

### ImGui Panel Options

- **Simulation**
  - `dt`: Time step (stability limit shown)
  - `Alpha`: Thermal diffusivity
  - `Steps/Frame`: Simulation iterations per render frame

- **Heat Sources**
  - Add/remove point sources
  - Adjust intensity and radius
  - Enable/disable sun source

- **Rendering**
  - Emissivity slider
  - Color palette selection
  - Temperature range (min/max)

---

## Physics Background

### Heat Equation (2D)

$$\frac{\partial T}{\partial t} = \alpha \nabla^2 T + Q$$

Where:
- $T$ = Temperature field
- $\alpha$ = Thermal diffusivity (m²/s)
- $Q$ = Heat source term

### Finite Difference Discretization

$$T_{i,j}^{n+1} = T_{i,j}^n + \alpha \Delta t \left( \frac{T_{i+1,j}^n - 2T_{i,j}^n + T_{i-1,j}^n}{\Delta x^2} + \frac{T_{i,j+1}^n - 2T_{i,j}^n + T_{i,j-1}^n}{\Delta y^2} \right)$$

### Stability Condition (CFL)

$$\Delta t \leq \frac{\Delta x^2}{4\alpha}$$ (for 2D explicit scheme)

### Stefan-Boltzmann Law

$$M = \epsilon \sigma T^4$$

Where:
- $M$ = Radiant exitance (W/m²)
- $\epsilon$ = Surface emissivity (0-1)
- $\sigma$ = Stefan-Boltzmann constant (5.67×10⁻⁸ W/m²K⁴)
- $T$ = Absolute temperature (K)

### LWIR Band Radiance

For 8-14 μm thermal imaging, we integrate Planck's law over the band:

$$L_{band} = \int_{\lambda_1}^{\lambda_2} \frac{2hc^2}{\lambda^5} \frac{1}{e^{hc/\lambda k_B T} - 1} d\lambda$$

---

## Extending to 3D

### Architectural Pathway

The codebase is designed for straightforward 3D extension:

1. **Data Structures**: `SimulationParams` already uses `glm::ivec3` for dimensions
2. **Memory Layout**: Change from 2D `(y * width + x)` to 3D `(z * width * height + y * width + x)`
3. **Kernel Modifications**:
   - Add z-dimension loop/indexing
   - Expand shared memory halo to 3D (26-neighbor stencil)
   - Update boundary condition logic for 6 faces

### 3D Heat Equation

$$\frac{\partial T}{\partial t} = \alpha \left( \frac{\partial^2 T}{\partial x^2} + \frac{\partial^2 T}{\partial y^2} + \frac{\partial^2 T}{\partial z^2} \right) + Q$$

### Computational Considerations

- Memory: Increases by factor of `depth` (e.g., 512³ = 134M cells = 2GB)
- Compute: 6 neighbors vs 4 neighbors (50% more memory ops)
- Stability: $\Delta t \leq \frac{\Delta x^2}{6\alpha}$ (stricter than 2D)

### Enabling 3D Mode (Experimental)

```bash
cmake -B build -S . -DENABLE_3D_EXTENSION=ON
```

---

## Project Structure

```
gpu-ir-sim/
├── CMakeLists.txt          # Build configuration
├── vcpkg.json              # Dependency manifest
├── README.md               # This file
├── src/
│   ├── main.cpp            # Entry point
│   ├── app/
│   │   ├── App.cpp         # Application logic
│   │   └── App.hpp
│   ├── cuda/
│   │   ├── heat_solver.cu  # FDM heat equation solver
│   │   ├── heat_solver.cuh
│   │   ├── ir_renderer.cu  # IR radiance computation
│   │   └── ir_renderer.cuh
│   ├── render/
│   │   ├── GLRenderer.cpp  # OpenGL visualization
│   │   └── GLRenderer.hpp
│   └── util/
│       ├── CudaCheck.hpp   # CUDA error handling
│       └── Types.hpp       # Common type definitions
├── shaders/
│   ├── quad.vert           # Fullscreen quad vertex shader
│   └── texture.frag        # Texture display fragment shader
└── assets/
    └── colormaps/          # Colormap LUTs (optional)
```

---

## License

This project is submitted as coursework for ECE 6360 at the University of Houston.

---

## Acknowledgments

- NVIDIA CUDA Programming Guide
- "Numerical Recipes" for FDM methodology
- ImGui by Omar Cornut

