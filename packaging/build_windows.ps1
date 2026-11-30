param(
    [switch]$Standalone,
    [switch]$SkipTests
)

$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
Push-Location $RepoRoot

try {
    # Locate Python (.venv preferred)
    $VenvPython = Join-Path $RepoRoot ".venv\Scripts\python.exe"
    if (Test-Path $VenvPython) {
        $Python = $VenvPython
    } else {
        $PythonCmd = Get-Command python -ErrorAction SilentlyContinue
        if (-not $PythonCmd) {
            throw "Python not found. Activate .venv or install Python 3.11."
        }
        $Python = $PythonCmd.Source
    }

    # Generate app icons if missing and generator module is present
    $IconPath = Join-Path $RepoRoot "assets\silently.ico"
    $IconsPy = Join-Path $RepoRoot "silently\desktop\icons.py"
    if (-not (Test-Path $IconPath) -and (Test-Path $IconsPy)) {
        Write-Host "Generating application icons..."
        & $Python -m silently.desktop.icons
        if ($LASTEXITCODE -ne 0) {
            throw "Failed generating icons via silently.desktop.icons"
        }
    }

    # Detect PyInstaller & Inno Setup 6 for Mode A
    $HasPyInstaller = $false
    if (-not $Standalone) {
        $prevErr = $ErrorActionPreference
        $ErrorActionPreference = "Continue"
        try {
            & $Python -c "import importlib.util, sys; sys.exit(0 if importlib.util.find_spec('PyInstaller') else 1)" *> $null
            $HasPyInstaller = ($LASTEXITCODE -eq 0)
        } finally {
            $ErrorActionPreference = $prevErr
        }
    }

    $IsccExe = $null
    $IsccCmd = Get-Command ISCC.exe -ErrorAction SilentlyContinue
    if ($IsccCmd) {
        $IsccExe = $IsccCmd.Source
    } else {
        foreach ($cand in @(
            "C:\Program Files (x86)\Inno Setup 6\ISCC.exe",
            "C:\Program Files\Inno Setup 6\ISCC.exe"
        )) {
            if (Test-Path $cand) {
                $IsccExe = $cand
                break
            }
        }
    }

    if (-not $Standalone -and $HasPyInstaller -and $IsccExe) {
        $AppVersion = (& $Python -c "import pathlib, re; t = pathlib.Path('silently/__init__.py').read_text(encoding='utf-8'); m = re.search(r'__version__\s*=\s*[\x22\x27]([^\x22\x27]+)[\x22\x27]', t); print(m.group(1).strip() if m else '0.1.0')").Trim()
        if (-not $AppVersion) { $AppVersion = "0.1.0" }
        Write-Host "Mode A: Building Windows distribution v$AppVersion with PyInstaller + Inno Setup 6..."
        & $Python -m PyInstaller (Join-Path $RepoRoot "packaging\silently.spec") --noconfirm --clean
        if ($LASTEXITCODE -ne 0) {
            throw "PyInstaller build failed (exit $LASTEXITCODE)"
        }
        & $IsccExe "/DMyAppVersion=$AppVersion" (Join-Path $RepoRoot "packaging\installer.iss")
        if ($LASTEXITCODE -ne 0) {
            throw "Inno Setup build failed (exit $LASTEXITCODE)"
        }
    } else {
        Write-Host "Mode B: Offline standalone Windows build via packaging\build_standalone_win.py..."
        & $Python (Join-Path $RepoRoot "packaging\build_standalone_win.py")
        if ($LASTEXITCODE -ne 0) {
            throw "Standalone Windows build failed (exit $LASTEXITCODE)"
        }
    }

    $BuiltExe = Join-Path $RepoRoot "dist\Silently\Silently.exe"
    $SetupExe = Join-Path $RepoRoot "dist\Silently-Setup.exe"

    if (-not (Test-Path $BuiltExe)) {
        throw "Expected executable not found: $BuiltExe"
    }
    if (-not (Test-Path $SetupExe)) {
        throw "Expected installer not found: $SetupExe"
    }

    if (-not $SkipTests) {
        Write-Host "Running self-test on $BuiltExe..."
        $SelfTestFile = Join-Path $RepoRoot "build\self_test.txt"
        New-Item -ItemType Directory -Force -Path (Split-Path -Parent $SelfTestFile) | Out-Null
        if (Test-Path $SelfTestFile) { Remove-Item -Force $SelfTestFile }
        $prevErr = $ErrorActionPreference
        $ErrorActionPreference = "Continue"
        try {
            $env:SILENTLY_SELF_TEST_FILE = $SelfTestFile
            $p = Start-Process -FilePath $BuiltExe -ArgumentList "--self-test" -Wait -PassThru -NoNewWindow
            $TestCode = $p.ExitCode
        } finally {
            Remove-Item Env:\SILENTLY_SELF_TEST_FILE -ErrorAction SilentlyContinue
            $ErrorActionPreference = $prevErr
        }
        if ($TestCode -ne 0) {
            throw "Silently.exe --self-test failed (exit $TestCode)"
        }
        if (-not (Test-Path $SelfTestFile) -or ((Get-Content -Raw $SelfTestFile) -notmatch "SELF_TEST_OK")) {
            throw "Silently.exe --self-test did not write SELF_TEST_OK to $SelfTestFile"
        }
        Write-Host ((Get-Content -Raw $SelfTestFile).Trim())
    }

    $SetupSizeMB = [Math]::Round((Get-Item $SetupExe).Length / 1MB, 1)
    Write-Host ""
    Write-Host "Windows build complete:"
    Write-Host "  App:       $BuiltExe"
    Write-Host "  Installer: $SetupExe ($SetupSizeMB MB)"
}
finally {
    Pop-Location
}
