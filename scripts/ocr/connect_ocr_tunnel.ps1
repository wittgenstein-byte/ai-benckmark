<#
.SYNOPSIS
  Open SSH Tunnel from Windows to DGX Spark OCR Benchmark Web UI (:8080), Grafana (:3000), and Prometheus (:9090).

.EXAMPLE
  .\scripts\ocr\connect_ocr_tunnel.ps1 -Target user@dgx-spark
#>
param(
    [string]$Target = "",
    [int]$SshPort = 22,
    [int]$LocalOcrUiPort = 8080,
    [int]$RemoteOcrUiPort = 8080,
    [int]$LocalGrafanaPort = 3000,
    [int]$RemoteGrafanaPort = 3000,
    [int]$LocalPrometheusPort = 9090,
    [int]$RemotePrometheusPort = 9090
)

if ([string]::IsNullOrWhiteSpace($Target)) {
    $Target = "user@dgx-spark"
}

Write-Host "Opening SSH tunnel to ${Target} (port ${SshPort})..." -ForegroundColor Cyan
Write-Host "  OCR Benchmark UI -> http://localhost:${LocalOcrUiPort}" -ForegroundColor Green
Write-Host "  Grafana          -> http://localhost:${LocalGrafanaPort}" -ForegroundColor Green
Write-Host "  Prometheus       -> http://localhost:${LocalPrometheusPort}" -ForegroundColor Green
Write-Host "Press Ctrl+C to close the tunnel." -ForegroundColor Yellow

ssh -N -p $SshPort `
    -o ServerAliveInterval=30 `
    -o ServerAliveCountMax=3 `
    -L "${LocalOcrUiPort}:localhost:${RemoteOcrUiPort}" `
    -L "${LocalGrafanaPort}:localhost:${RemoteGrafanaPort}" `
    -L "${LocalPrometheusPort}:localhost:${RemotePrometheusPort}" `
    $Target
