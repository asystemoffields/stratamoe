# StrataMoE One-Command Windows 10/11 Installer (PowerShell)
# Usage:
#   .\install.ps1           # CPU build (AVX2; works on 8 GB+ Windows laptops, zero dGPU)
#   .\install.ps1 -Compat   # Maximum-compatibility SSE4.2 build (Celeron / Pentium / pre-2013 CPUs)
#   .\install.ps1 -Cuda     # 3-Tier NVIDIA CUDA hybrid (Spine+KV in VRAM, experts in RAM+NVMe)
#   .\install.ps1 -Vulkan   # 3-Tier Vulkan GPU hybrid (NVIDIA / AMD / Intel)
#   .\install.ps1 -Clean    # Reset build directories before configuring

param(
    [switch]$Compat,
    [switch]$Cuda,
    [switch]$Vulkan,
    [switch]$Clean
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Lcpp = Join-Path $Root "third_party\llama.cpp"
$ToolsBuild = Join-Path $Root "build\tools"
$LlamaBuild = Join-Path $Root "build\llama-stratamoe"
$LlamaRev = "d2b107c85f86c8d1c287da126690b0e99f4fad22"

foreach ($cmd in @("git", "cmake")) {
    if (-not (Get-Command $cmd -ErrorAction SilentlyContinue)) {
        Write-Error "Required tool '$cmd' not found in PATH. Install Git, CMake, and Python 3.10+ (or grab a pre-built ZIP from GitHub Releases)."
    }
}

function Test-PythonCmd {
    param([string]$Exe, [string[]]$ExtraArgs = @())
    if (-not (Get-Command $Exe -ErrorAction SilentlyContinue)) {
        return $false
    }
    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        & $Exe @ExtraArgs -c "import sys; sys.exit(0 if sys.version_info >= (3, 9) else 1)" *> $null
        return ($LASTEXITCODE -eq 0)
    } catch {
        return $false
    } finally {
        $ErrorActionPreference = $prevEap
    }
}

if (-not ((Test-PythonCmd "py" @("-3")) -or (Test-PythonCmd "python") -or (Test-PythonCmd "python3"))) {
    Write-Error "Python 3.9+ was not found (checked 'py -3', 'python', 'python3'). Install Python 3.10+ from https://www.python.org/downloads/ and check 'Add python.exe to PATH' (or grab a pre-built ZIP from GitHub Releases)."
}

$Backend = "cpu"
$GpuFlags = @("-DGGML_CUDA=OFF", "-DGGML_VULKAN=OFF")
if ($Cuda) {
    $Backend = "cuda"
    $GpuFlags = @("-DGGML_CUDA=ON", "-DGGML_VULKAN=OFF")
} elseif ($Vulkan) {
    $Backend = "vulkan"
    $GpuFlags = @("-DGGML_CUDA=OFF", "-DGGML_VULKAN=ON")
}

Write-Host "================================================================"
Write-Host "StrataMoE Windows Installer (backend=$Backend, compat=$Compat)"
Write-Host "================================================================"

if (-not (Test-Path $Lcpp)) {
    Write-Host ">>> Fetching ggml-org/llama.cpp ($LlamaRev)..."
    New-Item -ItemType Directory -Force -Path $Lcpp | Out-Null
    git -C $Lcpp init -q
    git -C $Lcpp remote add origin https://github.com/ggml-org/llama.cpp.git
    git -C $Lcpp fetch --depth 1 origin $LlamaRev
    git -C $Lcpp checkout -q FETCH_HEAD
    $Patch = Join-Path $Root "patches\llama-cpp-stratamoe.patch"
    if (Test-Path $Patch) {
        Write-Host ">>> Applying StrataMoE cross-platform backend patch..."
        git -C $Lcpp apply $Patch
    }
}

if ($Clean) {
    if (Test-Path $ToolsBuild) { Remove-Item -Recurse -Force $ToolsBuild }
    if (Test-Path $LlamaBuild) { Remove-Item -Recurse -Force $LlamaBuild }
} else {
    $LlamaCache = Join-Path $LlamaBuild "CMakeCache.txt"
    if (Test-Path $LlamaCache) {
        $CacheTxt = Get-Content $LlamaCache -Raw -ErrorAction SilentlyContinue
        $PrevBackend = "cpu"
        if ($CacheTxt -match "(?m)^GGML_CUDA:BOOL=ON") { $PrevBackend = "cuda" }
        elseif ($CacheTxt -match "(?m)^GGML_VULKAN:BOOL=ON") { $PrevBackend = "vulkan" }
        if ($PrevBackend -ne $Backend) {
            Write-Host ">>> Backend changed ($PrevBackend -> $Backend); resetting $LlamaBuild ..."
            Remove-Item -Recurse -Force $LlamaBuild
        }
    }
}

$Avx2Opt = if ($Compat) { "OFF" } else { "ON" }

Write-Host ">>> Building stmoe_pack.exe & running all 7 correctness tests..."
cmake -S $Root -B $ToolsBuild -DSTRATAMOE_NATIVE=OFF "-DSTRATAMOE_AVX2=$Avx2Opt"
if ($LASTEXITCODE -ne 0) { throw "CMake configure for stmoe_pack failed!" }
cmake --build $ToolsBuild --config Release --parallel
if ($LASTEXITCODE -ne 0) { throw "Build of stmoe_pack failed!" }

$BinDir = Join-Path $Root "bin"
New-Item -ItemType Directory -Force -Path $BinDir | Out-Null
$PackExe = if (Test-Path (Join-Path $ToolsBuild "Release\stmoe_pack.exe")) { Join-Path $ToolsBuild "Release\stmoe_pack.exe" } else { Join-Path $ToolsBuild "stmoe_pack.exe" }
$TestExe = if (Test-Path (Join-Path $ToolsBuild "Release\test_correctness.exe")) { Join-Path $ToolsBuild "Release\test_correctness.exe" } else { Join-Path $ToolsBuild "test_correctness.exe" }
Copy-Item $PackExe (Join-Path $BinDir "stmoe_pack.exe") -Force

$TmpTest = Join-Path $Root ".test_tmp"
New-Item -ItemType Directory -Force -Path $TmpTest | Out-Null
& $TestExe (Join-Path $BinDir "stmoe_pack.exe") $TmpTest
if ($LASTEXITCODE -ne 0) { throw "test_correctness failed!" }
Remove-Item -Recurse -Force $TmpTest

Write-Host ">>> Building StrataMoE-powered llama.cpp ($Backend)..."
$ArchFlags = if ($Compat) {
    @("-DGGML_NATIVE=OFF", "-DGGML_SSE42=ON", "-DGGML_AVX=OFF", "-DGGML_AVX2=OFF", "-DGGML_BMI2=OFF")
} else {
    @("-DGGML_NATIVE=OFF", "-DGGML_AVX2=ON")
}

cmake -S $Lcpp -B $LlamaBuild `
    -DCMAKE_BUILD_TYPE=Release `
    @ArchFlags `
    @GpuFlags `
    -DGGML_BACKEND_DL=OFF `
    -DGGML_OPENMP=OFF `
    -DLLAMA_BUILD_TESTS=OFF `
    -DLLAMA_BUILD_EXAMPLES=OFF `
    -DLLAMA_BUILD_TOOLS=ON `
    -DLLAMA_OPENSSL=OFF
if ($LASTEXITCODE -ne 0) { throw "CMake configure for llama.cpp failed!" }

cmake --build $LlamaBuild --config Release --target llama-cli llama-server llama-bench --parallel
if ($LASTEXITCODE -ne 0) { throw "Build of llama.cpp failed!" }

Write-Host ""
Write-Host "================================================================"
Write-Host "StrataMoE Windows install complete! (backend: $Backend)"
Write-Host "Quick start (run from $Root or add it to your User PATH):"
Write-Host "  .\stratamoe.bat doctor"
Write-Host "  .\stratamoe.bat pull Asystemoffields/gemma-4-26B-A4B-it-StrataMoE --dir .\models"
if ($Backend -ne "cpu") {
    Write-Host "  # 3-Tier GPU Hybrid (Spine + KV in VRAM, hot experts in RAM, cold tail on NVMe):"
    Write-Host "  .\stratamoe.bat run   .\models\gemma-4-26B_q4_0-it.spine.gguf --ngl auto"
    Write-Host "  .\stratamoe.bat serve .\models\gemma-4-26B_q4_0-it.spine.gguf --ngl auto --port 8080"
} else {
    Write-Host "  .\stratamoe.bat run   .\models\gemma-4-26B_q4_0-it.spine.gguf"
    Write-Host "  .\stratamoe.bat serve .\models\gemma-4-26B_q4_0-it.spine.gguf --port 8080"
}
Write-Host "================================================================"
