$ErrorActionPreference = "Stop"

$configs = @(
  "configs/fastlivo2_none.yaml",
  "configs/fastlivo2_hard_gate.yaml",
  "configs/fastlivo2_soft_gate.yaml"
)

foreach ($config in $configs) {
  Write-Host "Running $config"
  mlgs-train --config $config
  if ($LASTEXITCODE -ne 0) {
    throw "Training failed for $config"
  }
}

