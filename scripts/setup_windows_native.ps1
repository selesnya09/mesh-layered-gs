param(
  [string]$EnvPrefix = "F:\conda-envs\meshgs",
  [string]$CondaExe = "D:\anaconda\Scripts\conda.exe"
)

$ErrorActionPreference = "Stop"
$projectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$cudaHome = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4"

if (-not (Test-Path -LiteralPath $CondaExe)) {
  throw "Conda not found: $CondaExe"
}
if (-not (Test-Path -LiteralPath (Join-Path $cudaHome "bin\nvcc.exe"))) {
  throw "CUDA Toolkit 12.4 not found at $cudaHome"
}

Write-Host "Creating Python 3.10 environment at $EnvPrefix"
& $CondaExe create --prefix $EnvPrefix python=3.10 pip -y
if ($LASTEXITCODE -ne 0) {
  throw "Conda environment creation failed"
}

& $CondaExe run --prefix $EnvPrefix python -m pip install `
  --upgrade pip setuptools wheel ninja
if ($LASTEXITCODE -ne 0) {
  throw "pip bootstrap failed"
}

& $CondaExe run --prefix $EnvPrefix python -m pip install `
  torch==2.5.1 torchvision==0.20.1 `
  --index-url https://download.pytorch.org/whl/cu124
if ($LASTEXITCODE -ne 0) {
  throw "PyTorch installation failed"
}

$env:CUDA_HOME = $cudaHome
$env:PATH = "$cudaHome\bin;$env:PATH"

Push-Location $projectRoot
try {
  & $CondaExe run --prefix $EnvPrefix python -m pip install -e ".[train,bag,dev]"
  if ($LASTEXITCODE -ne 0) {
    throw "Project installation failed. Install Visual Studio 2022 Build Tools with the C++ workload and retry."
  }

  & $CondaExe run --prefix $EnvPrefix mlgs-check `
    --config "configs\fastlivo2_soft_gate.yaml"
}
finally {
  Pop-Location
}

