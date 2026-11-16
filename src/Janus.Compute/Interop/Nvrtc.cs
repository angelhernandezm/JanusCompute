// ============================================================================
// JanusCompute
// File: Nvrtc.cs
// Author: Angel Hernandez (me@angelhernandezm.com)
// Description:
//     Function-pointer bindings for the NVRTC runtime compilation library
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
using System.Runtime.InteropServices;

namespace Janus.Compute.Interop;

/// <summary>
/// Binds the NVRTC runtime compilation library through unmanaged function pointers resolved at runtime.
/// </summary>
internal sealed unsafe class Nvrtc {
    /// <summary>
    /// NVRTC_SUCCESS.
    /// </summary>
    internal const int Success = 0;

    /// <summary>
    /// NVRTC_ERROR_COMPILATION.
    /// </summary>
    internal const int ErrorCompilation = 6;

    /// <summary>The nvrtcVersion function pointer.</summary>
    private readonly delegate* unmanaged<int*, int*, int> _nvrtcVersion;

    /// <summary>The nvrtcGetErrorString function pointer.</summary>
    private readonly delegate* unmanaged<int, byte*> _nvrtcGetErrorString;

    /// <summary>The nvrtcCreateProgram function pointer.</summary>
    private readonly delegate* unmanaged<IntPtr*, byte*, byte*, int, byte**, byte**, int> _nvrtcCreateProgram;

    /// <summary>The nvrtcDestroyProgram function pointer.</summary>
    private readonly delegate* unmanaged<IntPtr*, int> _nvrtcDestroyProgram;

    /// <summary>The nvrtcCompileProgram function pointer.</summary>
    private readonly delegate* unmanaged<IntPtr, int, byte**, int> _nvrtcCompileProgram;

    /// <summary>The nvrtcGetPTXSize function pointer.</summary>
    private readonly delegate* unmanaged<IntPtr, nuint*, int> _nvrtcGetPTXSize;

    /// <summary>The nvrtcGetPTX function pointer.</summary>
    private readonly delegate* unmanaged<IntPtr, byte*, int> _nvrtcGetPTX;

    /// <summary>The nvrtcGetProgramLogSize function pointer.</summary>
    private readonly delegate* unmanaged<IntPtr, nuint*, int> _nvrtcGetProgramLogSize;

    /// <summary>The nvrtcGetProgramLog function pointer.</summary>
    private readonly delegate* unmanaged<IntPtr, byte*, int> _nvrtcGetProgramLog;

    /// <summary>
    /// Initializes a new instance of the <see cref="Nvrtc" /> class.
    /// </summary>
    /// <param name="library">The handle of the loaded NVRTC library.</param>
    private Nvrtc(IntPtr library) {
        _nvrtcVersion = (delegate* unmanaged<int*, int*, int>)NativeLibrary.GetExport(library, "nvrtcVersion");
        _nvrtcGetErrorString = (delegate* unmanaged<int, byte*>)NativeLibrary.GetExport(library, "nvrtcGetErrorString");
        _nvrtcCreateProgram = (delegate* unmanaged<IntPtr*, byte*, byte*, int, byte**, byte**, int>)NativeLibrary.GetExport(library, "nvrtcCreateProgram");
        _nvrtcDestroyProgram = (delegate* unmanaged<IntPtr*, int>)NativeLibrary.GetExport(library, "nvrtcDestroyProgram");
        _nvrtcCompileProgram = (delegate* unmanaged<IntPtr, int, byte**, int>)NativeLibrary.GetExport(library, "nvrtcCompileProgram");
        _nvrtcGetPTXSize = (delegate* unmanaged<IntPtr, nuint*, int>)NativeLibrary.GetExport(library, "nvrtcGetPTXSize");
        _nvrtcGetPTX = (delegate* unmanaged<IntPtr, byte*, int>)NativeLibrary.GetExport(library, "nvrtcGetPTX");
        _nvrtcGetProgramLogSize = (delegate* unmanaged<IntPtr, nuint*, int>)NativeLibrary.GetExport(library, "nvrtcGetProgramLogSize");
        _nvrtcGetProgramLog = (delegate* unmanaged<IntPtr, byte*, int>)NativeLibrary.GetExport(library, "nvrtcGetProgramLog");

        int major, minor;
        Check(_nvrtcVersion(&major, &minor), "nvrtcVersion");
        Version = new Version(major, minor);
    }

    /// <summary>
    /// Gets the NVRTC version.
    /// </summary>
    /// <value>The version.</value>
    internal Version Version { get; }

    /// <summary>
    /// Tries to load NVRTC and bind every function used by Janus Compute.
    /// </summary>
    /// <param name="nvrtc">The bound library when successful.</param>
    /// <param name="failureReason">The reason for the failure, when unsuccessful.</param>
    /// <returns><c>true</c> if NVRTC was loaded and bound; otherwise, <c>false</c>.</returns>
    internal static bool TryCreate(out Nvrtc? nvrtc, out string? failureReason) {
        nvrtc = null;

        if (!NativeLibraryLocator.TryLoadNvrtc(out var library, out var probed)) {
            failureReason = $"NVRTC library not found (probed: {string.Join(", ", probed)}). Install the CUDA Toolkit or the NVRTC redistributable, or set {NativeLibraryLocator.NvrtcPathVariable}.";
            return false;
        }

        try {
            nvrtc = new Nvrtc(library);
            failureReason = null;
            return true;
        } catch (EntryPointNotFoundException ex) {
            failureReason = $"NVRTC library is incompatible: {ex.Message}";
            return false;
        }
    }

    /// <summary>
    /// Compiles CUDA C++ source to PTX.
    /// </summary>
    /// <param name="source">The CUDA C++ source.</param>
    /// <param name="programName">The program name used in compiler diagnostics.</param>
    /// <param name="options">The compiler options.</param>
    /// <param name="ptx">The null-terminated PTX image when compilation succeeds.</param>
    /// <param name="log">The compiler log.</param>
    /// <returns><c>true</c> if compilation succeeded; otherwise, <c>false</c>.</returns>
    /// <exception cref="JanusCudaException">An NVRTC call failed for a reason other than a compilation error.</exception>
    internal bool Compile(string source, string programName, IReadOnlyList<string> options, out byte[] ptx, out string log) {
        var sourceBytes = Utf8.NullTerminated(source);
        var nameBytes = Utf8.NullTerminated(programName);
        var optionHandles = new GCHandle[options.Count];
        var optionPointers = new IntPtr[options.Count];

        try {
            for (var i = 0; i < options.Count; i++) {
                optionHandles[i] = GCHandle.Alloc(Utf8.NullTerminated(options[i]), GCHandleType.Pinned);
                optionPointers[i] = optionHandles[i].AddrOfPinnedObject();
            }

            IntPtr program;
            fixed (byte* src = sourceBytes)
            fixed (byte* name = nameBytes)
                Check(_nvrtcCreateProgram(&program, src, name, 0, null, null), "nvrtcCreateProgram");

            try {
                int result;
                fixed (IntPtr* opts = optionPointers)
                    result = _nvrtcCompileProgram(program, options.Count, (byte**)opts);

                log = GetLog(program);

                if (result == ErrorCompilation) {
                    ptx = [];
                    return false;
                }

                Check(result, "nvrtcCompileProgram");

                nuint size;
                Check(_nvrtcGetPTXSize(program, &size), "nvrtcGetPTXSize");
                ptx = new byte[(int)size];
                fixed (byte* buffer = ptx)
                    Check(_nvrtcGetPTX(program, buffer), "nvrtcGetPTX");

                return true;
            } finally {
                _nvrtcDestroyProgram(&program);
            }
        } finally {
            foreach (var handle in optionHandles) {
                if (handle.IsAllocated)
                    handle.Free();
            }
        }
    }

    /// <summary>
    /// Reads the compiler log of a program.
    /// </summary>
    /// <param name="program">The NVRTC program handle.</param>
    /// <returns>System.String.</returns>
    private string GetLog(IntPtr program) {
        nuint size;
        if (_nvrtcGetProgramLogSize(program, &size) != Success || size <= 1)
            return string.Empty;

        var buffer = new byte[(int)size];
        fixed (byte* log = buffer) {
            if (_nvrtcGetProgramLog(program, log) != Success)
                return string.Empty;
        }

        return Utf8.Decode(buffer).Trim();
    }

    /// <summary>
    /// Throws a <see cref="JanusCudaException" /> if <paramref name="result" /> is not NVRTC_SUCCESS.
    /// </summary>
    /// <param name="result">The NVRTC result code.</param>
    /// <param name="operation">The API function that was called.</param>
    /// <exception cref="JanusCudaException">The call failed.</exception>
    private void Check(int result, string operation) {
        if (result != Success) {
            var name = Marshal.PtrToStringUTF8((IntPtr)_nvrtcGetErrorString(result)) ?? $"NVRTC_ERROR_{result}";
            throw new JanusCudaException(operation, result, name);
        }
    }
}
