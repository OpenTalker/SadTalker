# Download the standard SadTalker models and face detectors (PR #800).
[CmdletBinding()]
param([string]$Destination = (Split-Path -Parent $PSScriptRoot))

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$models = 'https://github.com/OpenTalker/SadTalker/releases/download/v0.0.2-rc'
$detectors = 'https://github.com/xinntao/facexlib/releases/download/v0.1.0'

function Save-SadTalkerAsset {
    param($BaseUrl, $RelativePath, $ExpectedHash)
    $path = Join-Path $Destination $RelativePath
    if (Test-Path -LiteralPath $path) {
        if ((Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash -ne $ExpectedHash) {
            throw "Unexpected SHA256 for $path. Back up the existing file before retrying."
        }
        Write-Output "Verified $path"
        return
    }
    [void][System.IO.Directory]::CreateDirectory((Split-Path -Parent $path))
    $part = "$path.$([guid]::NewGuid()).part"
    try {
        $name = Split-Path -Leaf $path
        Write-Output "Downloading $name"
        Invoke-WebRequest -UseBasicParsing -Uri "$BaseUrl/$name" -OutFile $part
        if ((Get-FileHash -LiteralPath $part -Algorithm SHA256).Hash -ne $ExpectedHash) {
            throw "Checksum mismatch for $name. Please retry."
        }
        [System.IO.File]::Move($part, $path)
    } finally {
        if (Test-Path -LiteralPath $part) {
            Remove-Item -LiteralPath $part -Force
        }
    }
}

$Destination = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Destination)
Save-SadTalkerAsset $models 'checkpoints/mapping_00109-model.pth.tar' '84a8642468a3fcfdd9ab6be955267043116c2bec2284686a5262f1eaf017f64c'
Save-SadTalkerAsset $models 'checkpoints/mapping_00229-model.pth.tar' '62a1e06006cc963220f6477438518ed86e9788226c62ae382ddc42fbcefb83f1'
Save-SadTalkerAsset $models 'checkpoints/SadTalker_V0.0.2_256.safetensors' 'c211f5d6de003516bf1bbda9f47049a4c9c99133b1ab565c6961e5af16477bff'
Save-SadTalkerAsset $models 'checkpoints/SadTalker_V0.0.2_512.safetensors' '0e063f7ff5258240bdb0f7690783a7b1374e6a4a81ce8fa33456f4cd49694340'
Save-SadTalkerAsset $detectors 'gfpgan/weights/alignment_WFLW_4HG.pth' 'bbfd137307a4c7debd5c283b9b0ce539466cee417ac0a155e184d857f9f2899c'
Save-SadTalkerAsset $detectors 'gfpgan/weights/detection_Resnet50_Final.pth' '6d1de9c2944f2ccddca5f5e010ea5ae64a39845a86311af6fdf30841b0a5a16d'
