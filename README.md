# JanusCompute

Run C# methods on NVIDIA GPUs by decorating them with attributes. Kernels are written as CUDA C++ strings, compiled at runtime with NVRTC and cached, while the C# method body serves as an automatic CPU fallback and correctness check. Source-generated, NativeAOT-friendly, cross-platform.

Like the two-faced Roman god it is named after, every Janus kernel has two faces: a **CUDA C++ kernel** that runs on the GPU, and a **C# reference implementation** that runs on the CPU when no GPU is available — or alongside the GPU, to prove the results match.

> **Status: preview.** The source generator, NVRTC compilation, PTX caching, CPU fallback and verification are covered by tests. The CUDA driver launch path is written against the CUDA Driver API but has **not yet been run on GPU hardware**; the GPU integration tests in `Janus.Compute.Testing` are the first thing to run on a machine with an NVIDIA GPU.

## Quick start

```csharp
using Janus.Compute;

public static partial class VectorKernels {
    // GPU face: CUDA C++, compiled at runtime by NVRTC.
    [JanusKernel(EntryPoint = "saxpy", Source = """
        extern "C" __global__ void saxpy(float a, const float* x, float* y, int n) {
            int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i < n) y[i] = a * x[i] + y[i];
        }
        """)]
    public static partial void Saxpy(float a, float[] x, [InOut] float[] y, int n);

    // CPU face: found by convention ({MethodName}Cpu) and used as fallback and verification reference.
    private static void SaxpyCpu(float a, float[] x, float[] y, int n) {
        for (var i = 0; i < n; i++) y[i] = a * x[i] + y[i];
    }
}

VectorKernels.Saxpy(2f, x, y, x.Length);   // GPU if available, CPU otherwise
```

The source generator writes the body of `Saxpy`: it validates the declaration at compile time, copies arrays to the GPU, launches one thread per element, copies outputs back, and wires in the CPU fallback and verification.

## How it works

```
 [JanusKernel] partial method ──► Roslyn source generator (compile time)
                                   • validates signature, source and CPU reference (JNS001–JNS013)
                                   • embeds the CUDA source (inline or from a .cu file)
                                   • generates argument marshalling and mode dispatch
                                          │
                                          ▼  (runtime, first call)
 CUDA C++ string ──► NVRTC ──► CUBIN for the exact GPU (sm_XY), or PTX as a fallback
                                   ──► in-memory + on-disk cache (SHA-256 key)
                                          │
                                          ▼
                       CUDA Driver API: load module, copy in, launch, copy out
                                          │
                     Verify mode: run the C# reference and compare every output
```

Native libraries are resolved at runtime with `NativeLibrary` and called through unmanaged function pointers — no `DllImport` with fixed library names, no reflection. Machines without CUDA simply report `IsGpuAvailable == false` and run on the CPU.

## Execution modes

| Mode | Behavior |
|---|---|
| `Auto` (default) | GPU when available and the work size is at least `MinimumGpuWorkItems`; otherwise CPU |
| `Gpu` | Always GPU; throws `JanusGpuUnavailableException` when there is none |
| `Cpu` | Always the C# reference implementation |
| `Verify` | GPU **and** CPU, comparing every output; throws `JanusVerificationException` on mismatch |

Precedence: `JanusRuntime.ModeOverride` › `JANUS_MODE` environment variable › `JanusKernelAttribute.Mode`.

## Attribute reference

| Property | Description |
|---|---|
| `EntryPoint` | Name of the `extern "C" __global__` function (required) |
| `Source` / `SourceFile` | Inline CUDA C++, or a `.cu` file added as `<AdditionalFiles>` (exactly one) |
| `CpuFallback` | CPU reference method name; defaults to `{MethodName}Cpu` |
| `LaunchSize` | Parameter that sets the thread count: an array (its length) or an integer; defaults to the first output array |
| `ThreadsPerBlock` | Threads per block, 1–1024 (default 256) |
| `Mode` | Requested execution mode (default `Auto`) |
| `MinimumGpuWorkItems` | Below this size `Auto` stays on the CPU, avoiding transfer overhead for small inputs |
| `Tolerance` | Relative tolerance for `Verify` on floating-point outputs (default 1e-4) |
| `CompilerOptions` | Extra NVRTC options, e.g. `-use_fast_math` |

**Parameters** map one-to-one, in order, to kernel parameters. Arrays of primitive numeric types become device pointers: inputs by default, `[Output]` (copied back, device memory zeroed first) or `[InOut]` (copied both ways). Primitive scalars (`float`, `double`, integers, `bool`) are passed by value.

## Kernels built at runtime

Kernel source is just a string, so it can be built while the application runs:

```csharp
var kernel = JanusRuntime.Compile("Scale", "scale", source);   // NVRTC + cache + module load
kernel.Launch(n, new KernelArguments().AddInput(a).AddOutput(c).AddScalar(k).AddScalar(n));

string ptx = KernelCompiler.CompileToPtxText(descriptor, "compute_86");   // NVRTC only, no GPU needed
byte[] cubin = KernelCompiler.CompileToCubin(descriptor, "sm_86");        // machine code for one GPU
```

The samples include `FormulaKernel`, which turns a formula typed by a user (`sin(x) * exp(-x / 10) + 0.5 * x ^ 2`) into both a CUDA kernel and a CPU evaluator. The formula is parsed against a whitelisted grammar and the CUDA code is generated from the parse tree, so user input can never inject arbitrary device code. **Never compile untrusted strings directly.**

## Compile-time diagnostics

| ID | Severity | Meaning |
|---|---|---|
| JNS001 | Error | Method must be a non-generic `partial void` declaration without a body |
| JNS002 | Error | Containing type must be `partial` |
| JNS003 | Error | Unsupported parameter type (or `ref`/`out`/`in`/`params`) |
| JNS004 | Error | `EntryPoint` not set |
| JNS005 | Error | Set exactly one of `Source` and `SourceFile` |
| JNS006 | Error | `SourceFile` not found in `AdditionalFiles` |
| JNS007 | Warning | No CPU reference implementation found |
| JNS008 | Error | `LaunchSize` does not name an array or integer parameter |
| JNS009 | Error | No array parameter to infer the launch size from |
| JNS010 | Error | `[Output]`/`[InOut]` on a scalar |
| JNS011 | Error | `ThreadsPerBlock` outside 1–1024 |
| JNS012 | Warning | Source does not declare `extern "C" __global__ void {EntryPoint}(` |
| JNS013 | Error | Static kernel with an instance CPU reference |

## Configuration

| Setting | Environment variable | Default |
|---|---|---|
| `JanusRuntime.ModeOverride` | `JANUS_MODE` | none |
| `JanusRuntime.CacheDirectory` | `JANUS_CACHE_DIR` (`none` disables) | `LocalApplicationData/JanusCompute/ptx` (CUBIN and PTX) |
| `JanusRuntime.Log` | — | none |
| `JanusRuntime.DebugInfo` | `JANUS_KERNEL_DEBUG` (`none`, `lineinfo`, `full`) | `none` |
| `JanusRuntime.KernelSourceDirectory` | `JANUS_KERNEL_SOURCE_DIR` | `%TEMP%/JanusCompute/sources` |
| NVRTC library path | `JANUS_NVRTC_PATH` (used as-is, even if newer than the driver) | probes `nvrtc64_{13,12,11}0_0.dll`, `libnvrtc.so.{13,12,11}`, `CUDA_PATH`, skipping majors newer than the driver |
| CUDA driver path | `JANUS_CUDA_DRIVER_PATH` | `nvcuda.dll`, `libcuda.so.1` |

## Debugging and profiling with NVIDIA Nsight

Kernel source normally exists only as a string in memory, so by default Nsight sees the kernels but has no source to show. Turn on debug information before the first kernel call:

| `JANUS_KERNEL_DEBUG` / `JanusRuntime.DebugInfo` | NVRTC options | Use with |
|---|---|---|
| `none` (default) | — | Production |
| `lineinfo` | `-lineinfo` | **Nsight Compute** source view and **Nsight Systems**; kernels stay optimized |
| `full` | `-G -lineinfo` | **Nsight CUDA debugger**: breakpoints, stepping, variables; kernels run much slower |

With debug information enabled, Janus writes each kernel's source to `JANUS_KERNEL_SOURCE_DIR` (default `%TEMP%/JanusCompute/sources`) and records that path in the debug information, so the tools can open it. Debug builds are cached separately from optimized ones.

Tips:
- Set `JANUS_MODE=Gpu` so `Auto` cannot choose the CPU for small inputs (Black-Scholes in the samples stays on the CPU below 10,000 options).
- Profile or debug the built executable (`Janus.Compute.Samples.exe`) directly rather than `dotnet run`, which starts a separate build process first.
- To set breakpoints, open the `.cu` file from the kernel source directory (`--verbose` prints its path). Point `JANUS_KERNEL_SOURCE_DIR` at a fixed folder so the path stays the same between runs.
- The samples accept `--kernel-debug lineinfo|full` as a shortcut.

## Requirements

- .NET 10
- For GPU execution: an NVIDIA GPU and driver, plus NVRTC (CUDA Toolkit or the NVRTC redistributable).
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

Tests that need NVRTC or a GPU are reported as skipped (inconclusive) when those are not installed. On Ubuntu, `sudo apt-get install libnvrtc12` is enough to run the NVRTC compilation tests without a GPU.

## Repository layout

| Project | Purpose |
|---|---|
| `src/Janus.Compute` | Runtime: attributes, NVRTC and CUDA Driver bindings, PTX cache, launch, verification |
| `src/Janus.Compute.Generators` | Roslyn incremental source generator (shipped inside the NuGet package) |
| `src/Janus.Compute.Samples` | Black-Scholes, Monte Carlo, SAXPY, matrix multiply, runtime formulas (NativeAOT) |
| `src/Janus.Compute.Testing` | MSTest suite: generator, compiler, verifier, samples and GPU integration tests |

## Roadmap

- 2D/3D launch configurations and shared memory
- Persistent device buffers to avoid re-copying data between calls
- Streams and asynchronous launches
- Calling cuBLAS / cuFFT through the same attribute model
- Translating a restricted subset of C# method bodies to CUDA C++

## Background

JanusCompute evolves an earlier prototype, [Native-dotNet-Metaprogramming](https://github.com/angelhernandezm/Native-dotNet-Metaprogramming), which ran attribute-decorated C# methods on the GPU through .NET Remoting interception and C++ AMP. Both technologies have since been retired; JanusCompute replaces them with compile-time source generation and runtime compilation through NVRTC.

CUDA and NVRTC are trademarks of NVIDIA Corporation. JanusCompute is an independent project and is not affiliated with NVIDIA.

## License

[MIT](LICENSE)
