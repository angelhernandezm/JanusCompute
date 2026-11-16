// ============================================================================
// JanusCompute
// File: KernelArguments.cs
// Author: Angel Hernandez (me@angelhernandezm.com)
// Description:
//     Collects kernel arguments and moves array data between host and device around a launch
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
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace Janus.Compute;

/// <summary>
/// Collects the arguments of a kernel launch, in parameter order. Arrays are copied to device memory
/// before the launch and, for outputs, copied back afterwards; scalars are passed by value.
/// </summary>
/// <remarks>
/// The generated code builds one instance per call. It can also be used directly with
/// <see cref="CompiledKernel.Launch" /> for kernels compiled at runtime.
/// </remarks>
public sealed class KernelArguments {
    /// <summary>
    /// The largest scalar size supported, in bytes.
    /// </summary>
    private const int MaxScalarSize = 8;

    /// <summary>
    /// The arguments added so far.
    /// </summary>
    private readonly List<Argument> _arguments;

    /// <summary>
    /// Initializes a new instance of the <see cref="KernelArguments" /> class.
    /// </summary>
    /// <param name="capacity">The expected number of arguments.</param>
    public KernelArguments(int capacity = 4) {
        _arguments = new List<Argument>(capacity);
    }

    /// <summary>
    /// Gets the number of arguments.
    /// </summary>
    /// <value>The count.</value>
    public int Count => _arguments.Count;

    /// <summary>
    /// Adds an input array. It is copied to the device and passed as <c>const T*</c>.
    /// </summary>
    /// <typeparam name="T">The element type.</typeparam>
    /// <param name="data">The array.</param>
    /// <returns>This instance, for chaining.</returns>
    public KernelArguments AddInput<T>(T[] data) where T : unmanaged => AddArray(data, ArgumentDirection.Input);

    /// <summary>
    /// Adds an output array. Device memory is zeroed, passed as <c>T*</c> and copied back after the launch.
    /// </summary>
    /// <typeparam name="T">The element type.</typeparam>
    /// <param name="data">The array that receives the results.</param>
    /// <returns>This instance, for chaining.</returns>
    public KernelArguments AddOutput<T>(T[] data) where T : unmanaged => AddArray(data, ArgumentDirection.Output);

    /// <summary>
    /// Adds an input/output array. It is copied to the device, passed as <c>T*</c> and copied back after the launch.
    /// </summary>
    /// <typeparam name="T">The element type.</typeparam>
    /// <param name="data">The array.</param>
    /// <returns>This instance, for chaining.</returns>
    public KernelArguments AddInOut<T>(T[] data) where T : unmanaged => AddArray(data, ArgumentDirection.InOut);

    /// <summary>
    /// Adds a scalar argument passed by value.
    /// </summary>
    /// <typeparam name="T">The scalar type (at most 8 bytes).</typeparam>
    /// <param name="value">The value.</param>
    /// <returns>This instance, for chaining.</returns>
    /// <exception cref="System.ArgumentException">The scalar is larger than 8 bytes.</exception>
    public KernelArguments AddScalar<T>(T value) where T : unmanaged {
        if (Unsafe.SizeOf<T>() > MaxScalarSize)
            throw new ArgumentException($"Scalar arguments larger than {MaxScalarSize} bytes are not supported.", nameof(value));

        ulong bits = 0;
        Unsafe.WriteUnaligned(ref Unsafe.As<ulong, byte>(ref bits), value);
        _arguments.Add(new Argument(null, ArgumentDirection.Scalar, bits));
        return this;
    }

    /// <summary>
    /// Adds an array argument.
    /// </summary>
    /// <typeparam name="T">The element type.</typeparam>
    /// <param name="data">The array.</param>
    /// <param name="direction">The transfer direction.</param>
    /// <returns>This instance, for chaining.</returns>
    private KernelArguments AddArray<T>(T[] data, ArgumentDirection direction) where T : unmanaged {
        ArgumentNullException.ThrowIfNull(data);
        _arguments.Add(new Argument(data, direction, 0));
        return this;
    }

    /// <summary>
    /// Copies arrays to the device, launches the kernel, waits, copies outputs back and frees device memory.
    /// </summary>
    /// <param name="kernel">The compiled kernel.</param>
    /// <param name="workItems">The number of threads to launch.</param>
    internal unsafe void Launch(CompiledKernel kernel, long workItems) {
        if (workItems == 0)
            return;

        var device = kernel.Device;
        var driver = device.Driver;
        var threadsPerBlock = (uint)kernel.Descriptor.ThreadsPerBlock;
        var blocks = (workItems + threadsPerBlock - 1) / threadsPerBlock;
        if (blocks > int.MaxValue)
            throw new ArgumentOutOfRangeException(nameof(workItems), $"{workItems} work items exceed the maximum grid size.");

        var count = _arguments.Count;
        var devicePointers = new ulong[count];
        var values = (ulong*)NativeMemory.AllocZeroed((nuint)Math.Max(count, 1), sizeof(ulong));
        var parameters = (void**)NativeMemory.AllocZeroed((nuint)Math.Max(count, 1), (nuint)sizeof(void*));

        device.MakeCurrent();

        try {
            for (var i = 0; i < count; i++) {
                var argument = _arguments[i];

                if (argument.Direction == ArgumentDirection.Scalar) {
                    values[i] = argument.ScalarBits;
                } else {
                    var array = argument.Array!;
                    var bytes = (nuint)Buffer.ByteLength(array);

                    if (bytes > 0) {
                        devicePointers[i] = driver.MemAlloc(bytes);

                        if (argument.Direction == ArgumentDirection.Output) {
                            driver.MemsetD8(devicePointers[i], 0, bytes);
                        } else {
                            fixed (byte* host = &MemoryMarshal.GetArrayDataReference(array))
                                driver.MemcpyHtoD(devicePointers[i], host, bytes);
                        }
                    }

                    values[i] = devicePointers[i];
                }

                parameters[i] = values + i;
            }

            driver.LaunchKernel(kernel.Function, (uint)blocks, threadsPerBlock, parameters);
            driver.CtxSynchronize();

            for (var i = 0; i < count; i++) {
                var argument = _arguments[i];
                if (argument.Direction is ArgumentDirection.Output or ArgumentDirection.InOut && devicePointers[i] != 0) {
                    var array = argument.Array!;
                    fixed (byte* host = &MemoryMarshal.GetArrayDataReference(array))
                        driver.MemcpyDtoH(host, devicePointers[i], (nuint)Buffer.ByteLength(array));
                }
            }
        } finally {
            foreach (var pointer in devicePointers) {
                if (pointer != 0)
                    driver.MemFree(pointer);
            }

            NativeMemory.Free(values);
            NativeMemory.Free(parameters);
        }
    }

    /// <summary>
    /// The direction in which an argument moves between host and device.
    /// </summary>
    private enum ArgumentDirection {
        /// <summary>Copied host to device.</summary>
        Input,

        /// <summary>Copied device to host.</summary>
        Output,

        /// <summary>Copied both ways.</summary>
        InOut,

        /// <summary>Passed by value.</summary>
        Scalar
    }

    /// <summary>
    /// A single kernel argument.
    /// </summary>
    /// <param name="Array">The array, for array arguments.</param>
    /// <param name="Direction">The transfer direction.</param>
    /// <param name="ScalarBits">The raw bits of a scalar argument.</param>
    private readonly record struct Argument(Array? Array, ArgumentDirection Direction, ulong ScalarBits);
}
