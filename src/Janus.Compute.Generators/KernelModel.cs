// ============================================================================
// JanusCompute
// File: KernelModel.cs
// Author: Angel Hernandez (me@angelhernandezm.com)
// Description:
//     Value-equatable models passed through the incremental generator pipeline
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
/// How a kernel parameter is passed to the GPU.
/// </summary>
internal enum ParameterKind {
    /// <summary>Scalar passed by value.</summary>
    Scalar,

    /// <summary>Array copied to the device only.</summary>
    Input,

    /// <summary>Array copied back from the device only.</summary>
    Output,

    /// <summary>Array copied both ways.</summary>
    InOut
}

/// <summary>
/// A containing type declaration that the generated code has to reopen.
/// </summary>
/// <param name="Keyword">The declaration keyword, for example <c>class</c> or <c>record struct</c>.</param>
/// <param name="Name">The type name including its type parameter list.</param>
internal sealed record ContainingTypeModel(string Keyword, string Name);

/// <summary>
/// A kernel method parameter.
/// </summary>
/// <param name="Name">The parameter name, escaped if it is a keyword.</param>
/// <param name="Type">The fully qualified parameter type.</param>
/// <param name="Kind">How the parameter is passed to the GPU.</param>
/// <param name="IsFloatingPoint">Whether the array element type is <c>float</c> or <c>double</c>.</param>
internal sealed record ParameterModel(string Name, string Type, ParameterKind Kind, bool IsFloatingPoint);

/// <summary>
/// Everything the emitter needs to generate one kernel method.
/// </summary>
internal sealed record KernelModel {
    /// <summary>Gets the namespace, or <c>null</c> for the global namespace.</summary>
    /// <value>The namespace.</value>
    public string? Namespace { get; init; }

    /// <summary>Gets the containing types, outermost first.</summary>
    /// <value>The containing types.</value>
    public EquatableArray<ContainingTypeModel> ContainingTypes { get; init; }

    /// <summary>Gets the display name used in diagnostics, for example <c>VectorKernels.Scale</c>.</summary>
    /// <value>The kernel name.</value>
    public string KernelName { get; init; } = string.Empty;

    /// <summary>Gets the method name.</summary>
    /// <value>The method name.</value>
    public string MethodName { get; init; } = string.Empty;

    /// <summary>Gets the method modifiers as declared, for example <c>public static partial</c>.</summary>
    /// <value>The modifiers.</value>
    public string Modifiers { get; init; } = string.Empty;

    /// <summary>Gets the method parameters.</summary>
    /// <value>The parameters.</value>
    public EquatableArray<ParameterModel> Parameters { get; init; }

    /// <summary>Gets the kernel entry point.</summary>
    /// <value>The entry point.</value>
    public string EntryPoint { get; init; } = string.Empty;

    /// <summary>Gets the inline CUDA source, when <c>Source</c> was used.</summary>
    /// <value>The source.</value>
    public string? Source { get; init; }

    /// <summary>Gets the CUDA source file path, when <c>SourceFile</c> was used.</summary>
    /// <value>The source file.</value>
    public string? SourceFile { get; init; }

    /// <summary>Gets the extra NVRTC compiler options.</summary>
    /// <value>The CUDA compiler options.</value>
    public string? CompilerOptions { get; init; }

    /// <summary>Gets the inline OpenCL source, when <c>OpenClSource</c> was used.</summary>
    /// <value>The OpenCL source.</value>
    public string? OpenClSource { get; init; }

    /// <summary>Gets the OpenCL source file path, when <c>OpenClSourceFile</c> was used.</summary>
    /// <value>The OpenCL source file.</value>
    public string? OpenClSourceFile { get; init; }

    /// <summary>Gets the extra OpenCL build options.</summary>
    /// <value>The OpenCL compiler options.</value>
    public string? OpenClCompilerOptions { get; init; }

    /// <summary>Gets the threads per block.</summary>
    /// <value>The threads per block.</value>
    public int ThreadsPerBlock { get; init; } = 256;

    /// <summary>Gets the requested execution mode as its numeric value.</summary>
    /// <value>The mode.</value>
    public int Mode { get; init; }

    /// <summary>Gets the minimum number of GPU work items.</summary>
    /// <value>The minimum GPU work items.</value>
    public long MinimumGpuWorkItems { get; init; }

    /// <summary>Gets the verification tolerance.</summary>
    /// <value>The tolerance.</value>
    public double Tolerance { get; init; } = 1e-4;

    /// <summary>Gets the CPU fallback method name, or <c>null</c> when there is none.</summary>
    /// <value>The CPU fallback.</value>
    public string? CpuFallback { get; init; }

    /// <summary>Gets the C# expression that computes the number of work items.</summary>
    /// <value>The launch size expression.</value>
    public string LaunchSizeExpression { get; init; } = "0L";

    /// <summary>Gets a suffix that makes generated member and file names unique across overloads.</summary>
    /// <value>The unique suffix.</value>
    public string UniqueSuffix { get; init; } = string.Empty;

    /// <summary>Gets the location of the method, used to report source-file diagnostics.</summary>
    /// <value>The location.</value>
    public LocationInfo? Location { get; init; }
}

/// <summary>
/// A diagnostic that can travel through the incremental pipeline.
/// </summary>
/// <param name="Descriptor">The diagnostic descriptor.</param>
/// <param name="Location">The location.</param>
/// <param name="Arguments">The message format arguments.</param>
internal sealed record DiagnosticInfo(DiagnosticDescriptor Descriptor, LocationInfo? Location, EquatableArray<string> Arguments) {
    /// <summary>
    /// Creates a diagnostic.
    /// </summary>
    /// <param name="descriptor">The diagnostic descriptor.</param>
    /// <param name="location">The location.</param>
    /// <param name="arguments">The message format arguments.</param>
    /// <returns>The <see cref="DiagnosticInfo" />.</returns>
    public static DiagnosticInfo Create(DiagnosticDescriptor descriptor, Location? location, params string[] arguments) {
        return new DiagnosticInfo(descriptor, LocationInfo.From(location), new EquatableArray<string>(arguments));
    }

    /// <summary>
    /// Converts this instance to a Roslyn <see cref="Diagnostic" />.
    /// </summary>
    /// <param name="compilation">The compilation whose syntax trees the location refers to.</param>
    /// <returns>The <see cref="Diagnostic" />.</returns>
    public Diagnostic ToDiagnostic(Compilation compilation) => Diagnostic.Create(Descriptor, Location?.ToLocation(compilation), [.. Arguments]);
}

/// <summary>
/// A value-equatable source location.
/// </summary>
/// <param name="FilePath">The file path.</param>
/// <param name="TextSpan">The text span.</param>
/// <param name="LineSpan">The line span.</param>
internal sealed record LocationInfo(string FilePath, Microsoft.CodeAnalysis.Text.TextSpan TextSpan, Microsoft.CodeAnalysis.Text.LinePositionSpan LineSpan) {
    /// <summary>
    /// Creates a <see cref="LocationInfo" /> from a Roslyn location.
    /// </summary>
    /// <param name="location">The location.</param>
    /// <returns>The <see cref="LocationInfo" />, or <c>null</c> when the location is not in source.</returns>
    public static LocationInfo? From(Location? location) {
        if (location is null || location.SourceTree is null)
            return null;
        return new LocationInfo(location.SourceTree.FilePath, location.SourceSpan, location.GetLineSpan().Span);
    }

    /// <summary>
    /// Converts this instance to a Roslyn <see cref="Microsoft.CodeAnalysis.Location" /> in the matching syntax tree,
    /// so that <c>#pragma warning disable</c> and editor squiggles work. Falls back to a file location.
    /// </summary>
    /// <param name="compilation">The compilation whose syntax trees the location refers to.</param>
    /// <returns>The <see cref="Microsoft.CodeAnalysis.Location" />.</returns>
    public Location ToLocation(Compilation compilation) {
        foreach (var tree in compilation.SyntaxTrees) {
            if (tree.FilePath == FilePath)
                return Microsoft.CodeAnalysis.Location.Create(tree, TextSpan);
        }

        return Microsoft.CodeAnalysis.Location.Create(FilePath, TextSpan, LineSpan);
    }
}

/// <summary>
/// The result of analyzing one <c>[JanusKernel]</c> method: a model when it is valid, plus any diagnostics.
/// </summary>
/// <param name="Model">The kernel model, or <c>null</c> when the method has errors.</param>
/// <param name="Diagnostics">The diagnostics.</param>
internal sealed record KernelAnalysis(KernelModel? Model, EquatableArray<DiagnosticInfo> Diagnostics);
