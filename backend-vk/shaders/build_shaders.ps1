# Reproducible offline GLSL -> SPIR-V compilation and validation script.
# Requires glslc and spirv-val (from Khronos Vulkan SDK) ONLY when regenerating
# checked-in SPIR-V artifacts. Ordinary Rust builds and runtime execution never
# invoke any shader compiler.
$ErrorActionPreference = "Stop"

$ShaderDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$SpvDir = Join-Path $ShaderDir "spv"
New-Item -ItemType Directory -Force -Path $SpvDir | Out-Null

$Glslc = if ($env:VULKAN_SDK -and (Test-Path "$env:VULKAN_SDK\Bin\glslc.exe")) {
    "$env:VULKAN_SDK\Bin\glslc.exe"
} else {
    (Get-Command glslc -ErrorAction Stop).Source
}

$SpirvVal = if ($env:VULKAN_SDK -and (Test-Path "$env:VULKAN_SDK\Bin\spirv-val.exe")) {
    "$env:VULKAN_SDK\Bin\spirv-val.exe"
} else {
    (Get-Command spirv-val -ErrorAction Stop).Source
}

$GlslcVersion = (& $Glslc --version) -join "`n"
$SpirvValVersion = (& $SpirvVal --version | Select-Object -First 1)

$Flags = @("--target-env=vulkan1.2", "--target-spv=spv1.5", "-O", "-fentry-point=main", "-I", $ShaderDir)

$SharedIncludes = @(
    "dense_decode.glsl",
    "dense_matvec_common.glsl",
    "dense_matmul_common.glsl",
    "dense_rmsnorm_common.glsl",
    "opt_matvec_subgroup_common.glsl",
    "attn_prefill_common.glsl"
)

$IncludeEntries = @()
foreach ($Inc in $SharedIncludes) {
    $IncPath = Join-Path $ShaderDir $Inc
    $IncHash = (Get-FileHash -Algorithm SHA256 $IncPath).Hash.ToLowerInvariant()
    $IncludeEntries += [ordered]@{
        file = "backend-vk/shaders/$Inc"
        sha256 = $IncHash
    }
}

$ShaderSpecs = @(
    # Runtime 6A foundation shaders (preserved verbatim)
    @{ name = "vector_add";                 wg = @(256, 1, 1); category = "foundation"; capability = "vulkan_1_2_baseline" },
    @{ name = "vector_scale";               wg = @(256, 1, 1); category = "foundation"; capability = "vulkan_1_2_baseline" },
    @{ name = "copy_bytes";                 wg = @(256, 1, 1); category = "foundation"; capability = "vulkan_1_2_baseline" },
    # Runtime 6B portable Vulkan 1.2 dense operator shaders
    @{ name = "dense_decode_verify";        wg = @(256, 1, 1); category = "dense_baseline"; capability = "vulkan_1_2_baseline" },
    @{ name = "dense_embedding_f32";        wg = @(256, 1, 1); category = "dense_baseline"; capability = "vulkan_1_2_baseline" },
    @{ name = "dense_embedding_f16";        wg = @(256, 1, 1); category = "dense_baseline"; capability = "vulkan_1_2_baseline" },
    @{ name = "dense_embedding_bf16";       wg = @(256, 1, 1); category = "dense_baseline"; capability = "vulkan_1_2_baseline" },
    @{ name = "dense_matvec_f32";           wg = @(64, 4, 1);  category = "dense_baseline"; capability = "vulkan_1_2_baseline" },
    @{ name = "dense_matvec_f16";           wg = @(64, 4, 1);  category = "dense_baseline"; capability = "vulkan_1_2_baseline" },
    @{ name = "dense_matvec_bf16";          wg = @(64, 4, 1);  category = "dense_baseline"; capability = "vulkan_1_2_baseline" },
    @{ name = "dense_matmul_16x64_f32";     wg = @(16, 16, 1); category = "dense_baseline"; capability = "vulkan_1_2_baseline" },
    @{ name = "dense_matmul_16x64_f16";     wg = @(16, 16, 1); category = "dense_baseline"; capability = "vulkan_1_2_baseline" },
    @{ name = "dense_matmul_16x64_bf16";    wg = @(16, 16, 1); category = "dense_baseline"; capability = "vulkan_1_2_baseline" },
    @{ name = "dense_matmul_64x64_f32";     wg = @(16, 16, 1); category = "dense_baseline"; capability = "vulkan_1_2_baseline" },
    @{ name = "dense_matmul_64x64_f16";     wg = @(16, 16, 1); category = "dense_baseline"; capability = "vulkan_1_2_baseline" },
    @{ name = "dense_matmul_64x64_bf16";    wg = @(16, 16, 1); category = "dense_baseline"; capability = "vulkan_1_2_baseline" },
    @{ name = "dense_rmsnorm_f32";          wg = @(256, 1, 1); category = "dense_baseline"; capability = "vulkan_1_2_baseline" },
    @{ name = "dense_rmsnorm_f16";          wg = @(256, 1, 1); category = "dense_baseline"; capability = "vulkan_1_2_baseline" },
    @{ name = "dense_rmsnorm_bf16";         wg = @(256, 1, 1); category = "dense_baseline"; capability = "vulkan_1_2_baseline" },
    @{ name = "dense_rope_split_half";      wg = @(256, 1, 1); category = "dense_baseline"; capability = "vulkan_1_2_baseline" },
    @{ name = "dense_swiglu";               wg = @(256, 1, 1); category = "dense_baseline"; capability = "vulkan_1_2_baseline" },
    @{ name = "dense_add";                  wg = @(256, 1, 1); category = "dense_baseline"; capability = "vulkan_1_2_baseline" },
    # Runtime 6B optional hardware-specific subgroup-assisted matvec shaders
    @{ name = "opt_matvec_subgroup_f32";    wg = @(64, 4, 1);  category = "optional_subgroup"; capability = "subgroup_arithmetic_compute" },
    @{ name = "opt_matvec_subgroup_f16";    wg = @(64, 4, 1);  category = "optional_subgroup"; capability = "subgroup_arithmetic_compute" },
    @{ name = "opt_matvec_subgroup_bf16";   wg = @(64, 4, 1);  category = "optional_subgroup"; capability = "subgroup_arithmetic_compute" },
    # Runtime 6C portable Vulkan 1.2 attention & GPU KV cache shaders
    @{ name = "attn_kv_append";             wg = @(256, 1, 1); category = "attention_baseline"; capability = "vulkan_1_2_baseline" },
    @{ name = "attn_decode_gqa";            wg = @(64, 1, 1);  category = "attention_baseline"; capability = "vulkan_1_2_baseline" },
    @{ name = "attn_prefill_token_major";   wg = @(64, 1, 1);  category = "attention_baseline"; capability = "vulkan_1_2_baseline" },
    @{ name = "attn_prefill_head_major";    wg = @(64, 1, 1);  category = "attention_baseline"; capability = "vulkan_1_2_baseline" }
)

$Entries = @()
foreach ($Spec in $ShaderSpecs) {
    $Name = $Spec.name
    $SrcPath = Join-Path $ShaderDir "$Name.comp"
    $OutPath = Join-Path $SpvDir "$Name.comp.spv"

    & $Glslc @Flags $SrcPath -o $OutPath
    if ($LASTEXITCODE -ne 0) {
        throw "glslc failed for $Name.comp with exit code $LASTEXITCODE"
    }

    & $SpirvVal --target-env vulkan1.2 $OutPath
    if ($LASTEXITCODE -ne 0) {
        throw "spirv-val failed for $Name.comp.spv with exit code $LASTEXITCODE"
    }

    $SrcHash = (Get-FileHash -Algorithm SHA256 $SrcPath).Hash.ToLowerInvariant()
    $SpvHash = (Get-FileHash -Algorithm SHA256 $OutPath).Hash.ToLowerInvariant()
    $SpvBytes = (Get-Item $OutPath).Length

    $Entries += [ordered]@{
        name = $Name
        category = $Spec.category
        required_capability = $Spec.capability
        entry_point = "main"
        workgroup_size = $Spec.wg
        source_file = "backend-vk/shaders/$Name.comp"
        source_sha256 = $SrcHash
        spv_file = "backend-vk/shaders/spv/$Name.comp.spv"
        spv_bytes = $SpvBytes
        spv_sha256 = $SpvHash
        validated_with = "spirv-val --target-env vulkan1.2"
    }
    Write-Host "OK $Name -> $SpvBytes bytes (sha256=$SpvHash)"
}

$Manifest = [ordered]@{
    schema_version = 2
    target_vulkan_env = "vulkan1.2"
    target_spv = "spv1.5"
    compiler_flags = @("--target-env=vulkan1.2", "--target-spv=spv1.5", "-O", "-fentry-point=main")
    glslc_version = $GlslcVersion
    spirv_val_version = $SpirvValVersion
    shared_includes = $IncludeEntries
    shaders = $Entries
}

$ManifestPath = Join-Path $ShaderDir "manifest.json"
$Manifest | ConvertTo-Json -Depth 6 | Set-Content -Encoding UTF8 $ManifestPath
Write-Host "Wrote $ManifestPath ($($Entries.Count) shaders validated)"
