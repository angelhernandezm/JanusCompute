// ============================================================================
// JanusCompute
// File: KernelArguments.cs
// Author: Angel Hernandez (me@angelhernandezm.com)
// Description:
//     Collects the arguments of a kernel launch in parameter order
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

namespace Janus.Compute;

/// <summary>
/// Collects the arguments of a kernel launch, in parameter order. Arrays are copied to device memory
/// before the launch and, for outputs, copied back afterwards; scalars are passed by value.
/// </summary>
/// <remarks>
/// The generated code builds one instance per call. It can also be used directly with
/// <see cref="CompiledKernel.Launch" /> for kernels compiled at runtime. The same arguments work with every backend.
/// </remarks>
public sealed class KernelArguments {
    /// <summary>
    /// The largest scalar size supported, in bytes.
    /// </summary>
    private const int MaxScalarSize = 8;

    /// <summary>
    /// The arguments added so far.
    /// </summary>
    private readonly List<KernelArgument> _arguments;

    /// <summary>
    /// Initializes a new instance of the <see cref="KernelArguments" /> class.
    /// </summary>
    /// <param name="capacity">The expected number of arguments.</param>
    public KernelArguments(int capacity = 4) {
        _arguments = new List<KernelArgument>(capacity);
    }

    /// <summary>
    /// Gets the number of arguments.
    /// </summary>
    /// <value>The count.</value>
    public int Count => _arguments.Count;

    /// <summary>
    /// Gets the arguments, in parameter order.
    /// </summary>
    /// <value>The arguments.</value>
    internal IReadOnlyList<KernelArgument> Items => _arguments;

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
    /// <remarks>OpenCL kernels cannot take <c>bool</c> arguments; use <c>int</c> for flags in kernels that have OpenCL source.</remarks>
    public KernelArguments AddScalar<T>(T value) where T : unmanaged {
        var size = Unsafe.SizeOf<T>();
        if (size > MaxScalarSize)
            throw new ArgumentException($"Scalar arguments larger than {MaxScalarSize} bytes are not supported.", nameof(value));

        ulong bits = 0;
        Unsafe.WriteUnaligned(ref Unsafe.As<ulong, byte>(ref bits), value);
        _arguments.Add(new KernelArgument(null, ArgumentDirection.Scalar, bits, size));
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
        _arguments.Add(new KernelArgument(data, direction, 0, 0));
        return this;
    }
}

/// <summary>
/// The direction in which an argument moves between host and device.
/// </summary>
internal enum ArgumentDirection {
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
/// <param name="ScalarBits">The raw bits of a scalar argument, little-endian in the low bytes.</param>
/// <param name="ScalarSize">The size of a scalar argument, in bytes.</param>
internal readonly record struct KernelArgument(Array? Array, ArgumentDirection Direction, ulong ScalarBits, int ScalarSize) {
    /// <summary>
    /// Gets a value indicating whether the argument is copied to the device before the launch.
    /// </summary>
    /// <value><c>true</c> for inputs and input/outputs; otherwise, <c>false</c>.</value>
    public bool CopiesIn => Direction is ArgumentDirection.Input or ArgumentDirection.InOut;

    /// <summary>
    /// Gets a value indicating whether the argument is copied back to the host after the launch.
    /// </summary>
    /// <value><c>true</c> for outputs and input/outputs; otherwise, <c>false</c>.</value>
    public bool CopiesOut => Direction is ArgumentDirection.Output or ArgumentDirection.InOut;
}
