# JanusCompute

[![build](https://github.com/angelhernandezm/JanusCompute/actions/workflows/build.yml/badge.svg?branch=master)](https://github.com/angelhernandezm/JanusCompute/actions/workflows/build.yml)
[![.NET 10](https://img.shields.io/badge/.NET-10-512BD4)](https://dotnet.microsoft.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Run C# methods on NVIDIA and Intel GPUs by decorating them with attributes. Kernels are written as CUDA C++ or OpenCL C strings and compiled at runtime — by NVRTC on NVIDIA GPUs, by the device driver on Intel GPUs — while a C# reference implementation serves as an automatic CPU fallback and correctness check. Source-generated, NativeAOT-friendly, cross-platform.

Like the two-faced Roman god it is named after, every Janus kernel has two faces: a **GPU kernel** (CUDA C++ for NVIDIA, OpenCL C for Intel and other GPUs) and a **C# reference implementation** that runs on the CPU when no GPU is available — or alongside the GPU, to prove the results match.

> **Status: preview.** Both backends have run on real hardware: CUDA on an NVIDIA RTX A500 Laptop GPU and OpenCL on an Intel Arc Pro Graphics integrated GPU, where every sample matches the C# reference in Verify mode (see [Results](#results)). The source generator, compilation, caching, CPU fallback and verification are also covered by tests, and the OpenCL backend is tested end to end in CI on PoCL, a CPU OpenCL runtime.

## Quick start

```csharp
using Janus.Compute;

public static partial class VectorKernels {
    // NVIDIA GPU face: CUDA C++, compiled at runtime by NVRTC.
    [JanusKernel(EntryPoint = "saxpy", Source = """
        extern "C" __global__ void saxpy(float a, const float* x, float* y, int n) {
            int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i < n) y[i] = a * x[i] + y[i];
        }
        """,
        // Intel (and other OpenCL) GPU face: OpenCL C, compiled at runtime by the device driver.
        OpenClSource = """
        __kernel void saxpy(float a, __global const float* x, __global float* y, int n) {
            int i = get_global_id(0);
            if (i < n) y[i] = a * x[i] + y[i];
        }
        """)]
    public static partial void Saxpy(float a, float[] x, [InOut] float[] y, int n);

    // CPU face: found by convention ({MethodName}Cpu) and used as fallback and verification reference.
    private static void SaxpyCpu(float a, float[] x, float[] y, int n) {
        for (var i = 0; i < n; i++) y[i] = a * x[i] + y[i];
    }
}

VectorKernels.Saxpy(2f, x, y, x.Length);   // NVIDIA GPU, else Intel GPU, else CPU
```

The source generator writes the body of `Saxpy`: it validates the declaration at compile time, copies arrays to the GPU, launches one thread per element, copies outputs back, and wires in the CPU fallback and verification. A kernel can have CUDA source, OpenCL source, or both; it only runs on backends it has source for.

## How it works

```
 [JanusKernel] partial method ──► Roslyn source generator (compile time)
                                   • validates signature, sources and CPU reference (JNS001–JNS014)
                                   • embeds CUDA and/or OpenCL source (inline, .cu or .cl files)
                                   • generates argument marshalling and mode dispatch
                                          │
                                          ▼  (runtime, first call: first available backend with source)
 ┌─ CUDA (NVIDIA) ───────────────────────────────┐   ┌─ OpenCL (Intel GPUs first) ──────────────┐
 │ CUDA C++ ──► NVRTC ──► CUBIN (or PTX)         │   │ OpenCL C ──► clBuildProgram (driver)     │
 │ cache in memory + on disk (SHA-256 key)       │   │ cache per device                         │
 │ Driver API: copy in, cuLaunchKernel, copy out │   │ copy in, clEnqueueNDRangeKernel, copy out│
 └───────────────────────────────────────────────┘   └──────────────────────────────────────────┘
                                          │
                     no backend available ──► C# reference implementation on the CPU
                     Verify mode ──► run the C# reference too and compare every output
```

Native libraries are resolved at runtime with `NativeLibrary` and called through unmanaged function pointers — no `DllImport` with fixed library names, no reflection, no native shim. Machines without a GPU simply report `IsGpuAvailable == false` and run on the CPU.

## Backends

| Backend | Kernel language | Compiler | Devices | Needs |
|---|---|---|---|---|
| `Cuda` | CUDA C++ (`Source`, `SourceFile`) | NVRTC | NVIDIA GPUs | NVIDIA driver + NVRTC |
| `OpenCl` | OpenCL C (`OpenClSource`, `OpenClSourceFile`) | built into the device driver | Intel GPUs (Arc, Iris Xe), other OpenCL GPUs | GPU driver only |

Kernels run on the first backend in `JanusRuntime.BackendOrder` (default `Cuda`, then `OpenCl`) that is available **and** for which the kernel has source; otherwise `Auto` falls back to the C# reference on the CPU.

The OpenCL device is chosen by `JanusRuntime.OpenClDeviceSelector` / `JANUS_OPENCL_DEVICE`:

| Value | Devices used |
|---|---|
| `gpu` (default) | GPUs only, Intel first. CPU OpenCL runtimes are skipped, because the C# reference is the CPU fallback |
| `cpu` | CPU OpenCL runtimes (Intel CPU runtime, PoCL) |
| `any` | All devices: GPUs first, Intel first within each group |
| any other text | Devices whose name, vendor or platform contains it, e.g. `Arc` or `NVIDIA` |

On a laptop with both an NVIDIA GPU and an Intel Arc GPU, the defaults give **CUDA on NVIDIA → OpenCL on Intel Arc → CPU**. Use `JANUS_BACKEND=opencl` to run on the Intel GPU even when CUDA is available.

OpenCL notes: kernels cannot take `bool` arguments (use `int`), and OpenCL C 1.2 is the safe language baseline across devices.

## Execution modes

| Mode | Behavior |
|---|---|
| `Auto` (default) | GPU when available and the work size is at least `MinimumGpuWorkItems`; otherwise CPU |
| `Gpu` | Always the first available backend the kernel has source for; throws `JanusGpuUnavailableException` when there is none |
| `Cpu` | Always the C# reference implementation |
| `Verify` | GPU **and** CPU, comparing every output; throws `JanusVerificationException` on mismatch |

Precedence: `JanusRuntime.ModeOverride` › `JANUS_MODE` environment variable › `JanusKernelAttribute.Mode`.

## Attribute reference

| Property | Description |
|---|---|
| `EntryPoint` | Name of the kernel function (required): `extern "C" __global__` in CUDA, `__kernel` in OpenCL. Both sources use the same name |
| `Source` / `SourceFile` | CUDA C++ inline, or a `.cu` file added as `<AdditionalFiles>` (at most one) |
| `OpenClSource` / `OpenClSourceFile` | OpenCL C inline, or a `.cl` file added as `<AdditionalFiles>` (at most one). At least one language is required |
| `CpuFallback` | CPU reference method name; defaults to `{MethodName}Cpu` |
| `LaunchSize` | Parameter that sets the thread count: an array (its length) or an integer; defaults to the first output array |
| `ThreadsPerBlock` | Threads per block (CUDA) or work-group size (OpenCL), 1–1024 (default 256); reduced automatically when an OpenCL device cannot run work-groups that large |
| `Mode` | Requested execution mode (default `Auto`) |
| `MinimumGpuWorkItems` | Below this size `Auto` stays on the CPU, avoiding transfer overhead for small inputs |
| `Tolerance` | Relative tolerance for `Verify` on floating-point outputs (default 1e-4) |
| `CompilerOptions` | Extra NVRTC options, e.g. `-use_fast_math` |
| `OpenClCompilerOptions` | Extra OpenCL build options, e.g. `-cl-fast-relaxed-math` |

**Parameters** map one-to-one, in order, to kernel parameters. Arrays of primitive numeric types become device pointers: inputs by default, `[Output]` (copied back, device memory zeroed first) or `[InOut]` (copied both ways). Primitive scalars (`float`, `double`, integers, `bool`) are passed by value; OpenCL kernels cannot take `bool`, so use `int` for flags in kernels with OpenCL source.

## Kernels built at runtime

Kernel source is just a string, so it can be built while the application runs:

```csharp
var kernel = JanusRuntime.Compile("Scale", "scale", source);   // NVRTC + cache + module load
kernel.Launch(n, new KernelArguments().AddInput(a).AddOutput(c).AddScalar(k).AddScalar(n));

var clKernel = JanusRuntime.CompileOpenCl("Scale", "scale", openClSource); // OpenCL device driver
clKernel.Launch(n, new KernelArguments().AddInput(a).AddOutput(c).AddScalar(k).AddScalar(n));

string ptx = KernelCompiler.CompileToPtxText(descriptor, "compute_86");   // NVRTC only, no GPU needed
byte[] cubin = KernelCompiler.CompileToCubin(descriptor, "sm_86");        // machine code for one GPU
```

The samples include `FormulaKernel`, which turns a formula typed by a user (`sin(x) * exp(-x / 10) + 0.5 * x ^ 2`) into a CUDA kernel, an OpenCL kernel and a CPU evaluator. The formula is parsed against a whitelisted grammar and the kernel code (CUDA and OpenCL) is generated from the parse tree, so user input can never inject arbitrary device code. **Never compile untrusted strings directly.**

## Compile-time diagnostics

| ID | Severity | Meaning |
|---|---|---|
| JNS001 | Error | Method must be a non-generic `partial void` declaration without a body |
| JNS002 | Error | Containing type must be `partial` |
| JNS003 | Error | Unsupported parameter type (or `ref`/`out`/`in`/`params`) |
| JNS004 | Error | `EntryPoint` not set |
| JNS005 | Error | No kernel source, or both the inline and file form of the same language |
| JNS006 | Error | `SourceFile` or `OpenClSourceFile` not found in `AdditionalFiles` |
| JNS007 | Warning | No CPU reference implementation found |
| JNS008 | Error | `LaunchSize` does not name an array or integer parameter |
| JNS009 | Error | No array parameter to infer the launch size from |
| JNS010 | Error | `[Output]`/`[InOut]` on a scalar |
| JNS011 | Error | `ThreadsPerBlock` outside 1–1024 |
| JNS012 | Warning | CUDA source does not declare `extern "C" __global__ void {EntryPoint}(` |
| JNS013 | Error | Static kernel with an instance CPU reference |
| JNS014 | Warning | OpenCL source does not declare `__kernel void {EntryPoint}(` |

## Configuration

| Setting | Environment variable | Default |
|---|---|---|
| `JanusRuntime.ModeOverride` | `JANUS_MODE` | none |
| `JanusRuntime.CacheDirectory` | `JANUS_CACHE_DIR` (`none` disables) | `LocalApplicationData/JanusCompute/ptx`: CUDA modules (CUBIN and PTX). OpenCL kernels are cached in memory per device; GPU drivers keep their own on-disk cache |
| `JanusRuntime.Log` | — | none |
| `JanusRuntime.DebugInfo` | `JANUS_KERNEL_DEBUG` (`none`, `lineinfo`, `full`) | `none` |
| `JanusRuntime.KernelSourceDirectory` | `JANUS_KERNEL_SOURCE_DIR` | `%TEMP%/JanusCompute/sources` |
| `JanusRuntime.BackendOrder` | `JANUS_BACKEND` (e.g. `opencl` or `opencl,cuda`) | `cuda,opencl` |
| `JanusRuntime.OpenClDeviceSelector` | `JANUS_OPENCL_DEVICE` (`gpu`, `cpu`, `any`, or a name) | `gpu` |
| OpenCL library path | `JANUS_OPENCL_PATH` | `OpenCL.dll`, `libOpenCL.so.1` |
| NVRTC library path | `JANUS_NVRTC_PATH` (used as-is, even if newer than the driver) | probes `nvrtc64_{13,12,11}0_0.dll`, `libnvrtc.so.{13,12,11}`, `CUDA_PATH`, skipping majors newer than the driver |
| CUDA driver path | `JANUS_CUDA_DRIVER_PATH` | `nvcuda.dll`, `libcuda.so.1` |

## Debugging and profiling

Kernel source normally exists only as a string in memory, so by default debuggers and profilers see the kernels but have no source to show. Turn on debug information before the first kernel call:

| `JANUS_KERNEL_DEBUG` / `JanusRuntime.DebugInfo` | NVRTC options | Use with |
|---|---|---|
| `none` (default) | — | Production |
| `lineinfo` | `-lineinfo` | **Nsight Compute** source view and **Nsight Systems**; kernels stay optimized |
| `full` | `-G -lineinfo` | **Nsight CUDA debugger**: breakpoints, stepping, variables; kernels run much slower |

On the OpenCL backend, `lineinfo` and `full` add `-g`; on Intel devices Janus also passes `-s <file>` (and `-cl-opt-disable` for `full`) so **Intel VTune Profiler** and the **Intel Distribution for GDB** can show the kernel source. VTune's GPU analyses (GPU Offload, GPU Compute/Media Hotspots) work on Intel GPUs only; on NVIDIA GPUs use Nsight Systems and Nsight Compute.

With debug information enabled, Janus writes each kernel's source to `JANUS_KERNEL_SOURCE_DIR` (default `%TEMP%/JanusCompute/sources`) and records that path in the debug information, so the tools can open it. Debug builds are cached separately from optimized ones.

Tips:
- Set `JANUS_MODE=Gpu` so `Auto` cannot choose the CPU for small inputs (Black-Scholes in the samples stays on the CPU below 10,000 options).
- Profile or debug the built executable (`Janus.Compute.Samples.exe`) directly rather than `dotnet run`, which starts a separate build process first.
- To set breakpoints, open the `.cu` (CUDA) or `.cl` (OpenCL) file from the kernel source directory (`--verbose` prints its path). Point `JANUS_KERNEL_SOURCE_DIR` at a fixed folder so the path stays the same between runs.
- The samples accept `--kernel-debug lineinfo|full` as a shortcut.

## Samples

`src/Janus.Compute.Samples` is a command-line app that runs every sample kernel and reports where it ran:

| Command | What it does |
|---|---|
| `info` | Backend order, availability of each backend, every OpenCL device (the selected one marked `*`), NVRTC version |
| `all` (default) | Runs every demo below |
| `saxpy`, `blackscholes`, `montecarlo`, `matmul` | Individual kernels |
| `formula "<expr>"` | Compiles a formula in `x` at runtime for CUDA and OpenCL |
| `ptx "<expr>"` | Prints the CUDA source and PTX generated for a formula (needs NVRTC only) |
| `opencl "<expr>"` | Prints the OpenCL source generated for a formula and builds it on the OpenCL device |

| Option | Values |
|---|---|
| `--mode` | `Auto` (default), `Gpu`, `Cpu`, `Verify` |
| `--backend` | `cuda,opencl` (default), `opencl`, `cuda`, `opencl,cuda` |
| `--opencl-device` | `gpu` (default), `cpu`, `any`, or part of a device name |
| `--size` | Problem size (default 1,000,000) |
| `--kernel-debug` | `none`, `lineinfo`, `full` |
| `--verbose` | Prints device selection, compilations, cache hits and verification results |

For example, to check each GPU of a laptop with an NVIDIA and an Intel GPU against the C# reference:

```bash
dotnet run --project src/Janus.Compute.Samples -- all --backend cuda --mode Verify --verbose
```

```bash
dotnet run --project src/Janus.Compute.Samples -- all --backend opencl --mode Verify --verbose
```

## Results

Measured on one laptop with both GPUs: an **NVIDIA RTX A500 Laptop GPU** (16 SMs, 4 GB, driver CUDA 13.2, NVRTC 13.4) and an **Intel Arc Pro Graphics** integrated GPU (OpenCL 3.0, shared memory), with an Intel Core Ultra CPU.

### Correctness

Every sample in `Verify` mode on both GPUs: all outputs match the C# reference.

| Kernel | NVIDIA max relative error | Intel max relative error |
|---|---|---|
| SAXPY (1M) | 0 (exact) | 0 (exact) |
| Black-Scholes (1M options) | 8.6e-6 | 6.1e-6 |
| Monte Carlo (1M paths) | 1.45e-5 | 1.45e-5 |
| Matrix multiply (512 × 512) | 0 (exact) | 3.6e-7 |
| Runtime formula (1M) | 2.1e-7 | 2.5e-7 |

The Monte Carlo price is identical on both vendors (10.4287), because each thread derives its random numbers from its own index: CUDA, OpenCL and C# simulate exactly the same paths.

### Performance

Release build, no debug information, second call of each kernel (already compiled). Times are end to end, including copying data to the GPU and back. The CPU baseline is the C# reference on all cores (`Parallel.For`).

| Kernel | Data moved | NVIDIA (CUDA) | Intel Arc (OpenCL) | CPU (C#) | Speed-up vs CPU (NVIDIA / Intel) |
|---|---|---|---|---|---|
| SAXPY (1M) | 12 MB | 7.0 ms | 5.5 ms | **1.2 ms** | 0.17× / 0.22× |
| Black-Scholes (1M options) | 20 MB | 9.9 ms | **7.2 ms** | 16.2 ms | 1.6× / 2.3× |
| Monte Carlo (1M paths) | 4 MB | 3.3 ms | **1.0 ms** | 5.4 ms | 1.6× / 5.4× |
| Matrix multiply (512 × 512) | 3 MB | 3.7 ms | **1.9 ms** | 24.7 ms | 6.7× / 13× |
| Runtime formula (1M) | 8 MB | 5.2 ms | **2.8 ms** | 16.7 ms | 3.2× / 6.0× |

Takeaways:
- **Arithmetic intensity decides the winner.** SAXPY is almost all data movement, so the CPU wins; matrix multiply is compute-heavy, so both GPUs win by 7 to 13×. This is why `MinimumGpuWorkItems` exists.
- **The integrated Intel Arc beat the discrete NVIDIA GPU in every kernel**, because its copies stay in system memory while the NVIDIA GPU's data crosses PCIe.
- **Part of the NVIDIA cost is Janus itself**: device memory is allocated, filled from pageable arrays and freed on every call. Persistent buffers and pinned memory are on the roadmap.
- **First calls**: 5 to 27 ms on NVIDIA (CUBIN from the disk cache) against 390 to 850 ms on Intel (OpenCL kernels are compiled in every new process).

These are single runs on one machine, so treat them as indicative. To reproduce:

```bash
dotnet run -c Release --project src/Janus.Compute.Samples -- all --backend cuda --mode Gpu
```

```bash
dotnet run -c Release --project src/Janus.Compute.Samples -- all --backend opencl --mode Gpu
```

```bash
dotnet run -c Release --project src/Janus.Compute.Samples -- all --mode Cpu
```

Unset `JANUS_KERNEL_DEBUG` first: debug builds disable compiler optimizations.

## Requirements

- .NET 10
- For Intel GPUs: the Intel graphics driver, which includes the OpenCL runtime and compiler. Nothing else; the oneAPI Toolkit is only needed for its tools (VTune, GDB).
- For NVIDIA GPUs: an NVIDIA driver, plus NVRTC (CUDA Toolkit or the NVRTC redistributable).
  - Janus reads the CUDA version the driver supports and loads the newest NVRTC with the same or an older **major** version (for example NVRTC 12.x on a CUDA 12.x driver, even if CUDA 13 is also installed).
  - Kernels are compiled to **CUBIN** (machine code) for the exact GPU, which runs on any driver of the same major version — so NVRTC 12.8 works with a CUDA 12.4 driver.
  - PTX is used only when NVRTC cannot target the GPU directly (a GPU newer than the NVRTC). PTX needs a driver at least as new as NVRTC; otherwise loading fails with `CUDA_ERROR_UNSUPPORTED_PTX_VERSION`, reported with both versions and a fix.
- Nothing extra for CPU-only execution.

## Building and testing

```bash
dotnet build src/JanusCompute.slnx
```

```bash
dotnet test src/JanusCompute.slnx
```

```bash
dotnet run --project src/Janus.Compute.Samples -- all --mode Verify --verbose
```

Tests that need NVRTC, OpenCL or a GPU are reported as skipped (inconclusive) when those are not installed. On Ubuntu, `sudo apt-get install libnvrtc12 pocl-opencl-icd` is enough to run the NVRTC compilation tests and the full OpenCL backend tests (on the CPU) without a GPU. The samples take `--backend opencl --opencl-device any` to do the same.

## Repository layout

| Project | Purpose |
|---|---|
| `src/Janus.Compute` | Runtime: attributes, backends (CUDA: NVRTC and Driver API; OpenCL), caching, launch, verification |
| `src/Janus.Compute.Generators` | Roslyn incremental source generator (shipped inside the NuGet package) |
| `src/Janus.Compute.Samples` | Black-Scholes, Monte Carlo, SAXPY, matrix multiply, runtime formulas (NativeAOT) |
| `src/Janus.Compute.Testing` | MSTest suite: generator, compilers, verifier, backend selection, OpenCL end-to-end and CUDA GPU tests |

## Roadmap

- 2D/3D launch configurations and shared memory
- Persistent device buffers and pinned host memory to cut the per-call allocation and copy overhead, and zero-copy buffers on integrated GPUs (Intel Arc shares memory with the CPU)
- A benchmark mode that repeats each kernel and reports copy time and kernel time separately
- One portable kernel source for simple kernels (macros that compile as both CUDA C++ and OpenCL C)
- OpenCL program binary cache on disk, and a Level Zero backend for Intel GPUs
- ITT (VTune) and NVTX (Nsight) markers around kernel launches and copies
- Streams and asynchronous launches
- Calling cuBLAS / cuFFT through the same attribute model
- Translating a restricted subset of C# method bodies to CUDA C++

## Background

JanusCompute evolves an earlier prototype, [Native-dotNet-Metaprogramming](https://github.com/angelhernandezm/Native-dotNet-Metaprogramming), which ran attribute-decorated C# methods on the GPU through .NET Remoting interception and C++ AMP. Both technologies have since been retired; JanusCompute replaces them with compile-time source generation and runtime compilation through NVRTC (NVIDIA) and OpenCL (Intel and other GPUs).

CUDA, NVRTC and Nsight are trademarks of NVIDIA Corporation. Intel, Arc, oneAPI and VTune are trademarks of Intel Corporation. OpenCL is a trademark of Apple Inc. used by permission by Khronos. JanusCompute is an independent project and is not affiliated with NVIDIA, Intel, Apple or Khronos.

## License

[MIT](LICENSE)
