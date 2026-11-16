# JanusCompute
Run C# methods on NVIDIA GPUs by decorating them with attributes. Kernels are written as CUDA C++ strings, compiled at runtime with NVRTC and cached, while the C# method body serves as an automatic CPU fallback and correctness check. Source-generated, NativeAOT-friendly, cross-platform.
