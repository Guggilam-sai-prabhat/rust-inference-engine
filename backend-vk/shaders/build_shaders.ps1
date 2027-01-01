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

$Flags = @("--target-env=vulkan1.2", "--target-spv=spv1.5", "-O", "-fentry-point=main")
$Shaders = @("vector_add", "vector_scale", "copy_bytes")

$Entries = @()
foreach ($Name in $Shaders) {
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
        entry_point = "main"
        workgroup_size = @(256, 1, 1)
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
    schema_version = 1
    target_vulkan_env = "vulkan1.2"
    target_spv = "spv1.5"
    compiler_flags = $Flags
    glslc_version = $GlslcVersion
    spirv_val_version = $SpirvValVersion
    shaders = $Entries
}

$ManifestPath = Join-Path $ShaderDir "manifest.json"
$Manifest | ConvertTo-Json -Depth 6 | Set-Content -Encoding UTF8 $ManifestPath
Write-Host "Wrote $ManifestPath"
