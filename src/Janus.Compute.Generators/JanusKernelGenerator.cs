// ============================================================================
// JanusCompute
// File: JanusKernelGenerator.cs
// Author: Angel Hernandez (me@angelhernandezm.com)
// Description:
//     Incremental source generator that implements [JanusKernel] partial methods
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
using System;
using System.Collections.Generic;
using System.Collections.Immutable;
using System.Linq;
using System.Text;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Microsoft.CodeAnalysis.CSharp.Syntax;

namespace Janus.Compute.Generators;

/// <summary>
/// Incremental source generator that implements every <c>[JanusKernel]</c> partial method: it embeds the
/// kernel source, builds the argument list, launches on the GPU and wires the CPU fallback and verification.
/// </summary>
[Generator(LanguageNames.CSharp)]
public sealed class JanusKernelGenerator : IIncrementalGenerator {
    /// <summary>
    /// Metadata name of the kernel attribute.
    /// </summary>
    internal const string KernelAttributeName = "Janus.Compute.JanusKernelAttribute";

    /// <summary>
    /// Metadata name of the output attribute.
    /// </summary>
    internal const string OutputAttributeName = "Janus.Compute.OutputAttribute";

    /// <summary>
    /// Metadata name of the input/output attribute.
    /// </summary>
    internal const string InOutAttributeName = "Janus.Compute.InOutAttribute";

    /// <summary>
    /// Display format for fully qualified, nullable-annotated type names.
    /// </summary>
    private static readonly SymbolDisplayFormat TypeFormat = SymbolDisplayFormat.FullyQualifiedFormat
        .AddMiscellaneousOptions(SymbolDisplayMiscellaneousOptions.IncludeNullableReferenceTypeModifier);

    /// <summary>
    /// Called to initialize the generator and register generation steps via callbacks on the <paramref name="context" />.
    /// </summary>
    /// <param name="context">The <see cref="IncrementalGeneratorInitializationContext" /> to register callbacks on.</param>
    public void Initialize(IncrementalGeneratorInitializationContext context) {
        var kernels = context.SyntaxProvider.ForAttributeWithMetadataName(
            KernelAttributeName,
            static (node, _) => node is MethodDeclarationSyntax,
            static (ctx, ct) => Analyze(ctx, ct));

        var kernelFiles = context.AdditionalTextsProvider
            .Where(static file => IsKernelFile(file.Path))
            .Select(static (file, ct) => new KernelFile(NormalizePath(file.Path), file.GetText(ct)?.ToString() ?? string.Empty))
            .Collect()
            .Select(static (files, _) => new EquatableArray<KernelFile>(files));

        var withFiles = kernels.Combine(kernelFiles);

        // Generated source. Depends only on value-equatable models, so it is fully incremental.
        context.RegisterSourceOutput(withFiles, static (spc, pair) => {
            var (analysis, files) = pair;
            if (analysis.Model is not { } model)
                return;

            var cudaSource = model.SourceFile is { } cudaFile ? ResolveSourceFile(cudaFile, files) : model.Source;
            var openClSource = model.OpenClSourceFile is { } openClFile ? ResolveSourceFile(openClFile, files) : model.OpenClSource;
            if ((model.SourceFile is null || cudaSource is not null) && (model.OpenClSourceFile is null || openClSource is not null))
                spc.AddSource($"{model.KernelName}.{model.UniqueSuffix}.g.cs", KernelEmitter.Emit(model, cudaSource, openClSource));
        });

        // Diagnostics. Mapped back onto the real syntax trees so that #pragma warning disable works.
        context.RegisterSourceOutput(withFiles.Combine(context.CompilationProvider), static (spc, pair) => {
            var ((analysis, files), compilation) = pair;

            foreach (var diagnostic in analysis.Diagnostics)
                spc.ReportDiagnostic(diagnostic.ToDiagnostic(compilation));

            if (analysis.Model is not { } model)
                return;

            var location = model.Location?.ToLocation(compilation);
            if (model.SourceFile is { } cudaFile) {
                var source = ResolveSourceFile(cudaFile, files);
                if (source is null)
                    spc.ReportDiagnostic(Diagnostic.Create(KernelDiagnostics.SourceFileNotFound, location, cudaFile));
                else if (!DeclaresEntryPoint(source, model.EntryPoint))
                    spc.ReportDiagnostic(Diagnostic.Create(KernelDiagnostics.EntryPointNotInSource, location, model.EntryPoint));
            }

            if (model.OpenClSourceFile is { } openClFile) {
                var source = ResolveSourceFile(openClFile, files);
                if (source is null)
                    spc.ReportDiagnostic(Diagnostic.Create(KernelDiagnostics.SourceFileNotFound, location, openClFile));
                else if (!DeclaresOpenClEntryPoint(source, model.EntryPoint))
                    spc.ReportDiagnostic(Diagnostic.Create(KernelDiagnostics.OpenClEntryPointNotInSource, location, model.EntryPoint));
            }
        });
    }

    /// <summary>
    /// Analyzes one <c>[JanusKernel]</c> method.
    /// </summary>
    /// <param name="context">The attribute syntax context.</param>
    /// <param name="cancellationToken">The cancellation token that can be used by other objects or threads to receive notice of cancellation.</param>
    /// <returns>The <see cref="KernelAnalysis" />.</returns>
    internal static KernelAnalysis Analyze(GeneratorAttributeSyntaxContext context, System.Threading.CancellationToken cancellationToken) {
        var diagnostics = new List<DiagnosticInfo>();
        var method = (IMethodSymbol)context.TargetSymbol;
        var syntax = (MethodDeclarationSyntax)context.TargetNode;
        var location = syntax.Identifier.GetLocation();
        var attribute = context.Attributes[0];
        var kernelName = $"{method.ContainingType.Name}.{method.Name}";

        // Method shape.
        if (!method.IsPartialDefinition || method.PartialImplementationPart is not null || !method.ReturnsVoid || method.IsGenericMethod)
            diagnostics.Add(DiagnosticInfo.Create(KernelDiagnostics.InvalidMethod, location, method.Name));

        // Containing types.
        var containingTypes = new List<ContainingTypeModel>();
        for (var node = syntax.Parent as TypeDeclarationSyntax; node is not null; node = node.Parent as TypeDeclarationSyntax) {
            if (!node.Modifiers.Any(SyntaxKind.PartialKeyword))
                diagnostics.Add(DiagnosticInfo.Create(KernelDiagnostics.TypeNotPartial, node.Identifier.GetLocation(), node.Identifier.ValueText));

            var keyword = node is RecordDeclarationSyntax record
                ? record.ClassOrStructKeyword.IsKind(SyntaxKind.StructKeyword) ? "record struct" : "record"
                : node.Keyword.ValueText;
            containingTypes.Insert(0, new ContainingTypeModel(keyword, node.Identifier.ValueText + (node.TypeParameterList?.ToString() ?? string.Empty)));
        }

        // Attribute arguments.
        var args = attribute.NamedArguments.ToDictionary(a => a.Key, a => a.Value);
        string? GetString(string name) => args.TryGetValue(name, out var value) ? value.Value as string : null;
        var entryPoint = GetString("EntryPoint") ?? string.Empty;
        var inlineSource = GetString("Source");
        var sourceFile = GetString("SourceFile");
        var openClInline = GetString("OpenClSource");
        var openClFile = GetString("OpenClSourceFile");
        var threadsPerBlock = args.TryGetValue("ThreadsPerBlock", out var tpb) && tpb.Value is int tpbValue ? tpbValue : 256;
        var mode = args.TryGetValue("Mode", out var modeArg) && modeArg.Value is int modeValue ? modeValue : 0;
        var minimumGpuWorkItems = args.TryGetValue("MinimumGpuWorkItems", out var min) && min.Value is long minValue ? minValue : 0L;
        var tolerance = args.TryGetValue("Tolerance", out var tol) && tol.Value is double tolValue ? tolValue : 1e-4;

        if (string.IsNullOrWhiteSpace(entryPoint))
            diagnostics.Add(DiagnosticInfo.Create(KernelDiagnostics.MissingEntryPoint, location, method.Name));

        var hasCuda = !string.IsNullOrEmpty(inlineSource) || !string.IsNullOrEmpty(sourceFile);
        var hasOpenCl = !string.IsNullOrEmpty(openClInline) || !string.IsNullOrEmpty(openClFile);
        var cudaConflict = !string.IsNullOrEmpty(inlineSource) && !string.IsNullOrEmpty(sourceFile);
        var openClConflict = !string.IsNullOrEmpty(openClInline) && !string.IsNullOrEmpty(openClFile);

        if ((!hasCuda && !hasOpenCl) || cudaConflict || openClConflict) {
            diagnostics.Add(DiagnosticInfo.Create(KernelDiagnostics.InvalidSource, location, method.Name));
        } else if (!string.IsNullOrWhiteSpace(entryPoint)) {
            if (!string.IsNullOrEmpty(inlineSource) && !DeclaresEntryPoint(inlineSource!, entryPoint))
                diagnostics.Add(DiagnosticInfo.Create(KernelDiagnostics.EntryPointNotInSource, location, entryPoint));
            if (!string.IsNullOrEmpty(openClInline) && !DeclaresOpenClEntryPoint(openClInline!, entryPoint))
                diagnostics.Add(DiagnosticInfo.Create(KernelDiagnostics.OpenClEntryPointNotInSource, location, entryPoint));
        }

        if (threadsPerBlock is < 1 or > 1024)
            diagnostics.Add(DiagnosticInfo.Create(KernelDiagnostics.InvalidThreadsPerBlock, location, threadsPerBlock.ToString()));

        // Parameters.
        var parameters = new List<ParameterModel>();
        foreach (var parameter in method.Parameters) {
            cancellationToken.ThrowIfCancellationRequested();
            var parameterLocation = parameter.Locations.FirstOrDefault() ?? location;
            var isOutput = HasAttribute(parameter, OutputAttributeName);
            var isInOut = HasAttribute(parameter, InOutAttributeName);
            var name = EscapeIdentifier(parameter.Name);
            var typeName = parameter.Type.ToDisplayString(TypeFormat);

            if (parameter.RefKind != RefKind.None || parameter.IsParams) {
                diagnostics.Add(DiagnosticInfo.Create(KernelDiagnostics.UnsupportedParameter, parameterLocation, parameter.Name, parameter.ToDisplayString()));
                continue;
            }

            if (parameter.Type is IArrayTypeSymbol { Rank: 1 } array && IsNumeric(array.ElementType.SpecialType)) {
                var kind = isInOut ? ParameterKind.InOut : isOutput ? ParameterKind.Output : ParameterKind.Input;
                var isFloat = array.ElementType.SpecialType is SpecialType.System_Single or SpecialType.System_Double;
                parameters.Add(new ParameterModel(name, typeName, kind, isFloat));
            } else if (IsNumeric(parameter.Type.SpecialType) || parameter.Type.SpecialType == SpecialType.System_Boolean) {
                if (isOutput || isInOut)
                    diagnostics.Add(DiagnosticInfo.Create(KernelDiagnostics.DirectionOnScalar, parameterLocation, parameter.Name));
                parameters.Add(new ParameterModel(name, typeName, ParameterKind.Scalar, false));
            } else {
                diagnostics.Add(DiagnosticInfo.Create(KernelDiagnostics.UnsupportedParameter, parameterLocation, parameter.Name, typeName));
            }
        }

        // Launch size.
        var launchSizeExpression = ResolveLaunchSize(GetString("LaunchSize"), method, location, kernelName, diagnostics);

        // CPU fallback.
        var cpuFallbackName = GetString("CpuFallback") ?? method.Name + "Cpu";
        var cpuFallback = FindCpuFallback(method, cpuFallbackName);
        if (cpuFallback is null) {
            diagnostics.Add(DiagnosticInfo.Create(KernelDiagnostics.MissingCpuFallback, location, method.Name, cpuFallbackName));
        } else if (method.IsStatic && !cpuFallback.IsStatic) {
            diagnostics.Add(DiagnosticInfo.Create(KernelDiagnostics.CpuFallbackNotStatic, location, method.Name, cpuFallbackName));
        }

        if (diagnostics.Any(d => d.Descriptor.DefaultSeverity == DiagnosticSeverity.Error))
            return new KernelAnalysis(null, new EquatableArray<DiagnosticInfo>(diagnostics));

        var model = new KernelModel {
            Namespace = method.ContainingNamespace.IsGlobalNamespace ? null : method.ContainingNamespace.ToDisplayString(),
            ContainingTypes = new EquatableArray<ContainingTypeModel>(containingTypes),
            KernelName = kernelName,
            MethodName = EscapeIdentifier(method.Name),
            Modifiers = syntax.Modifiers.ToString(),
            Parameters = new EquatableArray<ParameterModel>(parameters),
            EntryPoint = entryPoint,
            Source = string.IsNullOrEmpty(inlineSource) ? null : inlineSource,
            SourceFile = string.IsNullOrEmpty(sourceFile) ? null : sourceFile,
            CompilerOptions = GetString("CompilerOptions"),
            OpenClSource = string.IsNullOrEmpty(openClInline) ? null : openClInline,
            OpenClSourceFile = string.IsNullOrEmpty(openClFile) ? null : openClFile,
            OpenClCompilerOptions = GetString("OpenClCompilerOptions"),
            ThreadsPerBlock = threadsPerBlock,
            Mode = mode,
            MinimumGpuWorkItems = minimumGpuWorkItems,
            Tolerance = tolerance,
            CpuFallback = cpuFallback is null ? null : EscapeIdentifier(cpuFallback.Name),
            LaunchSizeExpression = launchSizeExpression,
            UniqueSuffix = ComputeSuffix(method),
            Location = LocationInfo.From(location)
        };

        return new KernelAnalysis(model, new EquatableArray<DiagnosticInfo>(diagnostics));
    }

    /// <summary>
    /// Resolves the C# expression that computes the number of work items.
    /// </summary>
    /// <param name="launchSize">The LaunchSize attribute value.</param>
    /// <param name="method">The kernel method.</param>
    /// <param name="location">The diagnostic location.</param>
    /// <param name="kernelName">The kernel display name.</param>
    /// <param name="diagnostics">The diagnostics list.</param>
    /// <returns>The C# expression.</returns>
    private static string ResolveLaunchSize(string? launchSize, IMethodSymbol method, Location location, string kernelName, List<DiagnosticInfo> diagnostics) {
        if (!string.IsNullOrEmpty(launchSize)) {
            var parameter = method.Parameters.FirstOrDefault(p => p.Name == launchSize);
            if (parameter?.Type is IArrayTypeSymbol)
                return $"(long){EscapeIdentifier(parameter.Name)}.Length";
            if (parameter is not null && IsInteger(parameter.Type.SpecialType))
                return $"(long){EscapeIdentifier(parameter.Name)}";

            diagnostics.Add(DiagnosticInfo.Create(KernelDiagnostics.InvalidLaunchSize, location, launchSize!, kernelName));
            return "0L";
        }

        var arrays = method.Parameters.Where(p => p.Type is IArrayTypeSymbol).ToList();
        var chosen = arrays.FirstOrDefault(p => HasAttribute(p, OutputAttributeName) || HasAttribute(p, InOutAttributeName)) ?? arrays.FirstOrDefault();
        if (chosen is null) {
            diagnostics.Add(DiagnosticInfo.Create(KernelDiagnostics.NoLaunchSize, location, method.Name));
            return "0L";
        }

        return $"(long){EscapeIdentifier(chosen.Name)}.Length";
    }

    /// <summary>
    /// Finds a CPU reference method with the same parameter types.
    /// </summary>
    /// <param name="method">The kernel method.</param>
    /// <param name="name">The CPU reference method name.</param>
    /// <returns>The <see cref="IMethodSymbol" />, or <c>null</c> when none matches.</returns>
    private static IMethodSymbol? FindCpuFallback(IMethodSymbol method, string name) {
        return method.ContainingType.GetMembers(name).OfType<IMethodSymbol>().FirstOrDefault(candidate =>
            !SymbolEqualityComparer.Default.Equals(candidate, method) &&
            candidate.ReturnsVoid &&
            !candidate.IsGenericMethod &&
            candidate.Parameters.Length == method.Parameters.Length &&
            candidate.Parameters.Zip(method.Parameters, (a, b) => a.RefKind == RefKind.None && SymbolEqualityComparer.Default.Equals(a.Type, b.Type)).All(x => x));
    }

    /// <summary>
    /// Determines whether a parameter carries the given attribute.
    /// </summary>
    /// <param name="parameter">The parameter.</param>
    /// <param name="attributeName">The attribute metadata name.</param>
    /// <returns><c>true</c> if the attribute is present; otherwise, <c>false</c>.</returns>
    private static bool HasAttribute(IParameterSymbol parameter, string attributeName) {
        return parameter.GetAttributes().Any(a => a.AttributeClass?.ToDisplayString() == attributeName);
    }

    /// <summary>
    /// Determines whether a special type is a primitive numeric type supported on the GPU.
    /// </summary>
    /// <param name="type">The special type.</param>
    /// <returns><c>true</c> if the type is supported; otherwise, <c>false</c>.</returns>
    private static bool IsNumeric(SpecialType type) {
        return type is SpecialType.System_Single or SpecialType.System_Double || IsInteger(type);
    }

    /// <summary>
    /// Determines whether a special type is a primitive integer type.
    /// </summary>
    /// <param name="type">The special type.</param>
    /// <returns><c>true</c> if the type is an integer; otherwise, <c>false</c>.</returns>
    private static bool IsInteger(SpecialType type) {
        return type is SpecialType.System_Byte or SpecialType.System_SByte or SpecialType.System_Int16 or SpecialType.System_UInt16
            or SpecialType.System_Int32 or SpecialType.System_UInt32 or SpecialType.System_Int64 or SpecialType.System_UInt64;
    }

    /// <summary>
    /// Checks whether CUDA source appears to declare an <c>extern "C"</c> kernel with the given name.
    /// </summary>
    /// <param name="source">The CUDA source.</param>
    /// <param name="entryPoint">The entry point.</param>
    /// <returns><c>true</c> if the declaration was found; otherwise, <c>false</c>.</returns>
    internal static bool DeclaresEntryPoint(string source, string entryPoint) {
        return source.Contains("extern \"C\"") && source.Contains("__global__") && System.Text.RegularExpressions.Regex.IsMatch(source, $@"\b{System.Text.RegularExpressions.Regex.Escape(entryPoint)}\s*\(");
    }

    /// <summary>
    /// Checks whether OpenCL C source appears to declare a <c>__kernel</c> function with the given name.
    /// </summary>
    /// <param name="source">The OpenCL source.</param>
    /// <param name="entryPoint">The entry point.</param>
    /// <returns><c>true</c> if the declaration was found; otherwise, <c>false</c>.</returns>
    internal static bool DeclaresOpenClEntryPoint(string source, string entryPoint) {
        return System.Text.RegularExpressions.Regex.IsMatch(source, $@"\b(?:__)?kernel\b[^;{{}}]*?\b{System.Text.RegularExpressions.Regex.Escape(entryPoint)}\s*\(");
    }

    /// <summary>
    /// Determines whether an additional file holds kernel source (<c>.cu</c>, <c>.cuh</c>, <c>.cl</c>).
    /// </summary>
    /// <param name="path">The file path.</param>
    /// <returns><c>true</c> if the file holds kernel source; otherwise, <c>false</c>.</returns>
    private static bool IsKernelFile(string path) {
        return path.EndsWith(".cu", StringComparison.OrdinalIgnoreCase) ||
               path.EndsWith(".cuh", StringComparison.OrdinalIgnoreCase) ||
               path.EndsWith(".cl", StringComparison.OrdinalIgnoreCase);
    }

    /// <summary>
    /// Finds an additional file whose path ends with the requested relative path.
    /// </summary>
    /// <param name="sourceFile">The requested path.</param>
    /// <param name="files">The kernel source additional files.</param>
    /// <returns>The file contents, or <c>null</c> when not found.</returns>
    internal static string? ResolveSourceFile(string sourceFile, EquatableArray<KernelFile> files) {
        var wanted = NormalizePath(sourceFile).TrimStart('/');
        foreach (var file in files) {
            if (file.Path.Equals(wanted, StringComparison.OrdinalIgnoreCase) || file.Path.EndsWith("/" + wanted, StringComparison.OrdinalIgnoreCase))
                return file.Text;
        }

        return null;
    }

    /// <summary>
    /// Normalizes directory separators to forward slashes.
    /// </summary>
    /// <param name="path">The path.</param>
    /// <returns>System.String.</returns>
    private static string NormalizePath(string path) => path.Replace('\\', '/');

    /// <summary>
    /// Prefixes an identifier with <c>@</c> when it is a C# keyword.
    /// </summary>
    /// <param name="name">The identifier.</param>
    /// <returns>System.String.</returns>
    private static string EscapeIdentifier(string name) {
        return SyntaxFacts.GetKeywordKind(name) != SyntaxKind.None ? "@" + name : name;
    }

    /// <summary>
    /// Computes a short, stable suffix from the method signature so overloads get unique names.
    /// </summary>
    /// <param name="method">The method.</param>
    /// <returns>An 8-character hexadecimal suffix.</returns>
    private static string ComputeSuffix(IMethodSymbol method) {
        var signature = method.ContainingType.ToDisplayString() + "." + method.Name + "(" + string.Join(",", method.Parameters.Select(p => p.Type.ToDisplayString())) + ")";
        unchecked {
            var hash = 2166136261u;
            foreach (var c in Encoding.UTF8.GetBytes(signature))
                hash = (hash ^ c) * 16777619u;
            return hash.ToString("x8");
        }
    }
}

/// <summary>
/// A kernel source file (<c>.cu</c>, <c>.cuh</c> or <c>.cl</c>) supplied through <c>AdditionalFiles</c>.
/// </summary>
/// <param name="Path">The normalized file path.</param>
/// <param name="Text">The file contents.</param>
internal sealed record KernelFile(string Path, string Text);
