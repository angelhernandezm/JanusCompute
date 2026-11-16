// ============================================================================
// JanusCompute
// File: KernelDescriptorTests.cs
// Author: Angel Hernandez (me@angelhernandezm.com)
// Description:
//     Tests for kernel descriptors and argument collection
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
namespace Janus.Compute.Testing.Runtime;

/// <summary>
/// Tests for <see cref="KernelDescriptor" /> and <see cref="KernelArguments" />.
/// </summary>
[TestClass]
public class KernelDescriptorTests {
    /// <summary>
    /// Compiler options must be split on spaces.
    /// </summary>
    [TestMethod]
    public void ParseOptions_SpaceSeparated_SplitsIntoOptions() {
        // Act
        var options = KernelDescriptor.ParseOptions("  -use_fast_math   --extra-device-vectorization ");

        // Assert
        CollectionAssert.AreEqual(new[] { "-use_fast_math", "--extra-device-vectorization" }, options.ToArray());
    }

    /// <summary>
    /// Empty options must produce an empty list.
    /// </summary>
    [TestMethod]
    public void ParseOptions_Null_ReturnsEmpty() {
        // Act & Assert
        Assert.AreEqual(0, KernelDescriptor.ParseOptions(null).Count);
    }

    /// <summary>
    /// Invalid threads per block must be rejected.
    /// </summary>
    /// <param name="threads">The threads per block.</param>
    [TestMethod]
    [DataRow(0)]
    [DataRow(1025)]
    public void Constructor_InvalidThreadsPerBlock_Throws(int threads) {
        // Act & Assert
        Assert.ThrowsExactly<ArgumentOutOfRangeException>(() => new KernelDescriptor("k", "k", "src", threadsPerBlock: threads));
    }

    /// <summary>
    /// Scalars larger than 8 bytes must be rejected.
    /// </summary>
    [TestMethod]
    public void AddScalar_LargerThanEightBytes_Throws() {
        // Act & Assert
        Assert.ThrowsExactly<ArgumentException>(() => new KernelArguments().AddScalar(1.0m));
    }

    /// <summary>
    /// Arguments must be counted in order.
    /// </summary>
    [TestMethod]
    public void Add_MixedArguments_CountsAll() {
        // Act
        var args = new KernelArguments().AddInput(new float[2]).AddOutput(new int[2]).AddInOut(new double[1]).AddScalar(3).AddScalar(true);

        // Assert
        Assert.AreEqual(5, args.Count);
    }
}
