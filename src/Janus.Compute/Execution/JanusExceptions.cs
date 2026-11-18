// ============================================================================
// JanusCompute
// File: JanusExceptions.cs
// Author: Angel Hernandez (me@angelhernandezm.com)
// Description:
//     Exception types raised by the Janus Compute runtime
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
namespace Janus.Compute;

/// <summary>
/// Base class for all exceptions thrown by Janus Compute.
/// </summary>
public class JanusException : Exception {
    /// <summary>
    /// Initializes a new instance of the <see cref="JanusException" /> class.
    /// </summary>
    /// <param name="message">The message that describes the error.</param>
    public JanusException(string message) : base(message) {
    }

    /// <summary>
    /// Initializes a new instance of the <see cref="JanusException" /> class.
    /// </summary>
    /// <param name="message">The message that describes the error.</param>
    /// <param name="innerException">The exception that is the cause of the current exception.</param>
    public JanusException(string message, Exception? innerException) : base(message, innerException) {
    }
}

/// <summary>
/// Thrown when GPU execution is required but no usable GPU, CUDA driver or NVRTC library is available.
/// </summary>
public sealed class JanusGpuUnavailableException : JanusException {
    /// <summary>
    /// Initializes a new instance of the <see cref="JanusGpuUnavailableException" /> class.
    /// </summary>
    /// <param name="message">The message that describes the error.</param>
    public JanusGpuUnavailableException(string message) : base(message) {
    }
}

/// <summary>
/// Thrown when NVRTC fails to compile a kernel. The full compiler log is available in <see cref="CompilerLog" />.
/// </summary>
public sealed class JanusCompilationException : JanusException {
    /// <summary>
    /// Initializes a new instance of the <see cref="JanusCompilationException" /> class.
    /// </summary>
    /// <param name="kernelName">Name of the kernel that failed to compile.</param>
    /// <param name="compilerLog">The NVRTC compiler log.</param>
    public JanusCompilationException(string kernelName, string compilerLog)
        : base($"NVRTC failed to compile kernel '{kernelName}':{Environment.NewLine}{compilerLog}") {
        KernelName = kernelName;
        CompilerLog = compilerLog;
    }

    /// <summary>
    /// Gets the name of the kernel that failed to compile.
    /// </summary>
    /// <value>The name of the kernel.</value>
    public string KernelName { get; }

    /// <summary>
    /// Gets the NVRTC compiler log.
    /// </summary>
    /// <value>The compiler log.</value>
    public string CompilerLog { get; }
}

/// <summary>
/// Thrown when a CUDA driver or NVRTC API call returns an error code.
/// </summary>
public sealed class JanusCudaException : JanusException {
    /// <summary>
    /// Initializes a new instance of the <see cref="JanusCudaException" /> class.
    /// </summary>
    /// <param name="operation">The API function that failed.</param>
    /// <param name="errorCode">The numeric error code returned by the API.</param>
    /// <param name="errorName">The symbolic name of the error, when known.</param>
    /// <param name="hint">An optional hint that helps fix the problem.</param>
    public JanusCudaException(string operation, int errorCode, string errorName, string? hint = null)
        : base($"{operation} failed with {errorName} ({errorCode}).{(hint is null ? string.Empty : " " + hint)}") {
        Operation = operation;
        ErrorCode = errorCode;
        ErrorName = errorName;
    }

    /// <summary>
    /// Gets the API function that failed.
    /// </summary>
    /// <value>The operation.</value>
    public string Operation { get; }

    /// <summary>
    /// Gets the numeric error code returned by the API.
    /// </summary>
    /// <value>The error code.</value>
    public int ErrorCode { get; }

    /// <summary>
    /// Gets the symbolic name of the error.
    /// </summary>
    /// <value>The name of the error.</value>
    public string ErrorName { get; }
}

/// <summary>
/// Thrown when an OpenCL API call returns an error code.
/// </summary>
public sealed class JanusOpenClException : JanusException {
    /// <summary>
    /// Initializes a new instance of the <see cref="JanusOpenClException" /> class.
    /// </summary>
    /// <param name="operation">The API function that failed.</param>
    /// <param name="errorCode">The numeric error code returned by the API.</param>
    /// <param name="errorName">The symbolic name of the error, when known.</param>
    /// <param name="hint">An optional hint that helps fix the problem.</param>
    public JanusOpenClException(string operation, int errorCode, string errorName, string? hint = null)
        : base($"{operation} failed with {errorName} ({errorCode}).{(hint is null ? string.Empty : " " + hint)}") {
        Operation = operation;
        ErrorCode = errorCode;
        ErrorName = errorName;
    }

    /// <summary>
    /// Gets the API function that failed.
    /// </summary>
    /// <value>The operation.</value>
    public string Operation { get; }

    /// <summary>
    /// Gets the numeric error code returned by the API.
    /// </summary>
    /// <value>The error code.</value>
    public int ErrorCode { get; }

    /// <summary>
    /// Gets the symbolic name of the error.
    /// </summary>
    /// <value>The name of the error.</value>
    public string ErrorName { get; }
}

/// <summary>
/// Thrown in <see cref="ExecutionMode.Verify" /> when GPU and CPU outputs differ by more than the tolerance.
/// </summary>
public sealed class JanusVerificationException : JanusException {
    /// <summary>
    /// Initializes a new instance of the <see cref="JanusVerificationException" /> class.
    /// </summary>
    /// <param name="report">The verification report that describes the mismatch.</param>
    public JanusVerificationException(VerificationReport report) : base(report.ToString()) {
        Report = report;
    }

    /// <summary>
    /// Gets the verification report that describes the mismatch.
    /// </summary>
    /// <value>The verification report.</value>
    public VerificationReport Report { get; }
}

/// <summary>
/// Thrown when the CPU path is needed but the kernel has no C# reference implementation.
/// </summary>
public sealed class JanusCpuFallbackMissingException : JanusException {
    /// <summary>
    /// Initializes a new instance of the <see cref="JanusCpuFallbackMissingException" /> class.
    /// </summary>
    /// <param name="kernelName">Name of the kernel.</param>
    public JanusCpuFallbackMissingException(string kernelName)
        : base($"Kernel '{kernelName}' needs to run on the CPU but has no C# reference implementation. Add a '{kernelName.Split('.')[^1]}Cpu' method or set JanusKernelAttribute.CpuFallback.") {
    }
}
