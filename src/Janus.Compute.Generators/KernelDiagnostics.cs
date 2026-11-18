// ============================================================================
// JanusCompute
// File: KernelDiagnostics.cs
// Author: Angel Hernandez (me@angelhernandezm.com)
// Description:
//     Compile-time diagnostics reported by the Janus Compute source generator
//
// License: MIT
// ============================================================================
//
// MIT License
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
// ============================================================================
using Microsoft.CodeAnalysis;

namespace Janus.Compute.Generators;

/// <summary>
/// Compile-time diagnostics reported by the Janus Compute source generator.
/// </summary>
internal static class KernelDiagnostics {
    /// <summary>
    /// The diagnostic category.
    /// </summary>
    private const string Category = "JanusCompute";

    /// <summary>
    /// JNS001: the kernel method has the wrong shape.
    /// </summary>
    public static readonly DiagnosticDescriptor InvalidMethod = new(
        "JNS001", "Invalid kernel method",
        "Kernel method '{0}' must be a non-generic 'partial void' method declaration without a body",
        Category, DiagnosticSeverity.Error, isEnabledByDefault: true);

    /// <summary>
    /// JNS002: a containing type is not partial.
    /// </summary>
    public static readonly DiagnosticDescriptor TypeNotPartial = new(
        "JNS002", "Containing type must be partial",
        "Type '{0}' contains a [JanusKernel] method and must be declared 'partial'",
        Category, DiagnosticSeverity.Error, isEnabledByDefault: true);

    /// <summary>
    /// JNS003: a parameter type is not supported.
    /// </summary>
    public static readonly DiagnosticDescriptor UnsupportedParameter = new(
        "JNS003", "Unsupported kernel parameter",
        "Parameter '{0}' of type '{1}' is not supported; use arrays of primitive numeric types or primitive scalars passed by value",
        Category, DiagnosticSeverity.Error, isEnabledByDefault: true);

    /// <summary>
    /// JNS004: the entry point is missing.
    /// </summary>
    public static readonly DiagnosticDescriptor MissingEntryPoint = new(
        "JNS004", "Missing kernel entry point",
        "Kernel method '{0}' must set JanusKernelAttribute.EntryPoint",
        Category, DiagnosticSeverity.Error, isEnabledByDefault: true);

    /// <summary>
    /// JNS005: both or neither of Source and SourceFile are set.
    /// </summary>
    public static readonly DiagnosticDescriptor InvalidSource = new(
        "JNS005", "Invalid kernel source",
        "Kernel method '{0}' must have CUDA source (Source or SourceFile), OpenCL source (OpenClSource or OpenClSourceFile), or both, with at most one of each pair",
        Category, DiagnosticSeverity.Error, isEnabledByDefault: true);

    /// <summary>
    /// JNS006: the source file was not found in AdditionalFiles.
    /// </summary>
    public static readonly DiagnosticDescriptor SourceFileNotFound = new(
        "JNS006", "Kernel source file not found",
        "Kernel source file '{0}' was not found; add it to the project as <AdditionalFiles Include=\"{0}\" />",
        Category, DiagnosticSeverity.Error, isEnabledByDefault: true);

    /// <summary>
    /// JNS007: no CPU reference implementation was found.
    /// </summary>
    public static readonly DiagnosticDescriptor MissingCpuFallback = new(
        "JNS007", "Missing CPU reference implementation",
        "Kernel method '{0}' has no CPU reference implementation; add a void method '{1}' with the same parameters, or Cpu and Verify modes will throw",
        Category, DiagnosticSeverity.Warning, isEnabledByDefault: true);

    /// <summary>
    /// JNS008: LaunchSize does not name a usable parameter.
    /// </summary>
    public static readonly DiagnosticDescriptor InvalidLaunchSize = new(
        "JNS008", "Invalid launch size",
        "LaunchSize '{0}' must name an array parameter or an integer parameter of '{1}'",
        Category, DiagnosticSeverity.Error, isEnabledByDefault: true);

    /// <summary>
    /// JNS009: the launch size cannot be inferred.
    /// </summary>
    public static readonly DiagnosticDescriptor NoLaunchSize = new(
        "JNS009", "Cannot infer launch size",
        "Kernel method '{0}' has no array parameter; set JanusKernelAttribute.LaunchSize to an integer parameter",
        Category, DiagnosticSeverity.Error, isEnabledByDefault: true);

    /// <summary>
    /// JNS010: [Output] or [InOut] on a scalar.
    /// </summary>
    public static readonly DiagnosticDescriptor DirectionOnScalar = new(
        "JNS010", "Direction attribute on scalar",
        "[Output] and [InOut] can only be applied to array parameters; '{0}' is a scalar",
        Category, DiagnosticSeverity.Error, isEnabledByDefault: true);

    /// <summary>
    /// JNS011: threads per block out of range.
    /// </summary>
    public static readonly DiagnosticDescriptor InvalidThreadsPerBlock = new(
        "JNS011", "Invalid threads per block",
        "ThreadsPerBlock must be between 1 and 1024, but was {0}",
        Category, DiagnosticSeverity.Error, isEnabledByDefault: true);

    /// <summary>
    /// JNS014: the OpenCL source does not appear to declare the entry point.
    /// </summary>
    public static readonly DiagnosticDescriptor OpenClEntryPointNotInSource = new(
        "JNS014", "Entry point not found in OpenCL kernel source",
        "The OpenCL kernel source does not appear to declare '__kernel void {0}(...)'",
        Category, DiagnosticSeverity.Warning, isEnabledByDefault: true);

    /// <summary>
    /// JNS012: the source does not appear to declare the entry point.
    /// </summary>
    public static readonly DiagnosticDescriptor EntryPointNotInSource = new(
        "JNS012", "Entry point not found in CUDA kernel source",
        "The CUDA kernel source does not appear to declare 'extern \"C\" __global__ void {0}(...)'; non-extern-C kernels have mangled names and cannot be found at runtime",
        Category, DiagnosticSeverity.Warning, isEnabledByDefault: true);

    /// <summary>
    /// JNS013: the CPU fallback is an instance method but the kernel is static.
    /// </summary>
    public static readonly DiagnosticDescriptor CpuFallbackNotStatic = new(
        "JNS013", "CPU reference must be static",
        "Kernel method '{0}' is static, so its CPU reference implementation '{1}' must also be static",
        Category, DiagnosticSeverity.Error, isEnabledByDefault: true);
}
