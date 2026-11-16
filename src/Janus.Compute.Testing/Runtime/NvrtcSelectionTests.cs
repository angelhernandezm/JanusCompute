// ============================================================================
// JanusCompute
// File: NvrtcSelectionTests.cs
// Author: Angel Hernandez (me@angelhernandezm.com)
// Description:
//     Tests for choosing an NVRTC version that the installed NVIDIA driver can run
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
using Janus.Compute.Interop;

namespace Janus.Compute.Testing.Runtime;

/// <summary>
/// Tests for choosing an NVRTC version that the installed NVIDIA driver can run.
/// </summary>
[TestClass]
public class NvrtcSelectionTests {
    /// <summary>
    /// NVRTC versions newer than the driver's CUDA major version must not be probed.
    /// </summary>
    [TestMethod]
    public void GetNvrtcMajors_Cuda12Driver_SkipsNvrtc13() {
        // Act
        var majors = NativeLibraryLocator.GetNvrtcMajors(12);

        // Assert
        CollectionAssert.AreEqual(new[] { 12, 11 }, majors.ToArray());
    }

    /// <summary>
    /// Without a driver every NVRTC version is probed, newest first.
    /// </summary>
    [TestMethod]
    public void GetNvrtcMajors_NoDriver_ProbesAllNewestFirst() {
        // Act
        var majors = NativeLibraryLocator.GetNvrtcMajors(null);

        // Assert
        CollectionAssert.AreEqual(new[] { 13, 12, 11 }, majors.ToArray());
    }

    /// <summary>
    /// On Windows the probed DLL names must follow the driver version.
    /// </summary>
    [TestMethod]
    public void GetNvrtcCandidates_Cuda12Driver_DoesNotListNvrtc13() {
        // Act
        var candidates = NativeLibraryLocator.GetNvrtcCandidates(12).ToList();

        // Assert
        Assert.IsFalse(candidates.Any(c => c.Contains("nvrtc64_130_0") || c.EndsWith("libnvrtc.so.13")), string.Join(", ", candidates));
        Assert.IsTrue(candidates.Any(c => c.Contains("nvrtc64_120_0") || c.EndsWith("libnvrtc.so.12")), string.Join(", ", candidates));
    }

    /// <summary>
    /// Compatibility holds within a CUDA major version, in either direction, but not across major versions.
    /// </summary>
    /// <param name="nvrtc">The NVRTC version.</param>
    /// <param name="driver">The driver CUDA version.</param>
    /// <param name="expected">Whether the versions are compatible.</param>
    [TestMethod]
    [DataRow("12.8", "12.4", true)]
    [DataRow("12.0", "12.8", true)]
    [DataRow("11.8", "12.4", true)]
    [DataRow("13.0", "12.9", false)]
    [DataRow("13.1", "13.0", true)]
    public void IsCompatible_Versions_MatchesCudaCompatibilityRules(string nvrtc, string driver, bool expected) {
        // Act
        var compatible = Nvrtc.IsCompatible(Version.Parse(nvrtc), Version.Parse(driver));

        // Assert
        Assert.AreEqual(expected, compatible);
    }
}
