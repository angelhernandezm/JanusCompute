// ============================================================================
// JanusCompute
// File: GeneratorHarness.cs
// Author: Angel Hernandez (me@angelhernandezm.com)
// Description:
//     Runs the Janus source generator over in-memory source for generator tests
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
using System.Collections.Immutable;
using Janus.Compute.Generators;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Microsoft.CodeAnalysis.Text;

namespace Janus.Compute.Testing.Generators;

/// <summary>
/// Runs the Janus source generator over in-memory source for generator tests.
/// </summary>
internal static class GeneratorHarness {
    /// <summary>
    /// Metadata references for the .NET runtime and Janus Compute.
    /// </summary>
    private static readonly Lazy<ImmutableArray<MetadataReference>> References = new(() =>
        ((string)AppContext.GetData("TRUSTED_PLATFORM_ASSEMBLIES")!)
            .Split(Path.PathSeparator)
            .Select(path => (MetadataReference)MetadataReference.CreateFromFile(path))
            .Append(MetadataReference.CreateFromFile(typeof(JanusKernelAttribute).Assembly.Location))
            .ToImmutableArray());

    /// <summary>
    /// Runs the generator.
    /// </summary>
    /// <param name="source">The C# source.</param>
    /// <param name="additionalFiles">Additional files as (path, contents) pairs.</param>
    /// <returns>The <see cref="GeneratorResult" />.</returns>
    public static GeneratorResult Run(string source, params (string Path, string Text)[] additionalFiles) {
        var compilation = CSharpCompilation.Create(
            "GeneratorTest",
            [CSharpSyntaxTree.ParseText(source, new CSharpParseOptions(LanguageVersion.Latest), path: "Test.cs")],
            References.Value,
            new CSharpCompilationOptions(OutputKind.DynamicallyLinkedLibrary, nullableContextOptions: NullableContextOptions.Enable));

        var texts = additionalFiles.Select(f => (AdditionalText)new InMemoryAdditionalText(f.Path, f.Text));
        GeneratorDriver driver = CSharpGeneratorDriver.Create(
            [new JanusKernelGenerator().AsSourceGenerator()],
            texts,
            new CSharpParseOptions(LanguageVersion.Latest));

        driver = driver.RunGeneratorsAndUpdateCompilation(compilation, out var output, out var generatorDiagnostics);
        var generated = driver.GetRunResult().GeneratedTrees.Select(t => t.ToString()).ToList();
        var compileErrors = output.GetDiagnostics().Where(d => d.Severity == DiagnosticSeverity.Error).ToList();
        return new GeneratorResult(generatorDiagnostics, generated, compileErrors);
    }

    /// <summary>
    /// The output of a generator run.
    /// </summary>
    /// <param name="Diagnostics">Diagnostics reported by the generator.</param>
    /// <param name="GeneratedSources">The generated source files.</param>
    /// <param name="CompilationErrors">Errors in the compilation after generation.</param>
    public sealed record GeneratorResult(ImmutableArray<Diagnostic> Diagnostics, IReadOnlyList<string> GeneratedSources, IReadOnlyList<Diagnostic> CompilationErrors) {
        /// <summary>
        /// Gets the IDs of the generator diagnostics.
        /// </summary>
        /// <value>The diagnostic IDs.</value>
        public IReadOnlyList<string> Ids => Diagnostics.Select(d => d.Id).ToList();
    }

    /// <summary>
    /// An additional file held in memory.
    /// </summary>
    /// <param name="path">The file path.</param>
    /// <param name="text">The file contents.</param>
    private sealed class InMemoryAdditionalText(string path, string text) : AdditionalText {
        /// <summary>
        /// Gets the path to the text.
        /// </summary>
        /// <value>The path.</value>
        public override string Path => path;

        /// <summary>
        /// Returns a <see cref="SourceText" /> with the contents of this file.
        /// </summary>
        /// <param name="cancellationToken">The cancellation token that can be used by other objects or threads to receive notice of cancellation.</param>
        /// <returns>The <see cref="SourceText" />.</returns>
        public override SourceText GetText(CancellationToken cancellationToken = default) => SourceText.From(text);
    }
}
