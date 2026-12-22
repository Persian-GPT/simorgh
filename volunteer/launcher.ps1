# Simorgh volunteer launcher (Windows). Started by Simorgh-Volunteer.bat; needs nothing installed.
# Everything goes into one folder (default: %USERPROFILE%\SimorghVolunteer). Delete it to remove it all.
# First run downloads Python and PyTorch (a few GB); later runs only check for code updates.
$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"   # Invoke-WebRequest is very slow with the progress bar
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

$Root = if ($env:SIMORGH_HOME) { $env:SIMORGH_HOME } else { Join-Path $env:USERPROFILE "SimorghVolunteer" }
$Repo = "https://github.com/Persian-GPT/simorgh"
New-Item -ItemType Directory -Force $Root | Out-Null

function Show-Message($text, $icon = "Information") {
    Add-Type -AssemblyName PresentationFramework
    [void][System.Windows.MessageBox]::Show($text, "داوطلب سیمرغ", "OK", $icon, "OK", "RtlReading")
}

# 1. An NVIDIA card with enough memory, checked before downloading gigabytes
$smi = (Get-Command nvidia-smi -ErrorAction SilentlyContinue).Source
if (-not $smi -and (Test-Path "$env:SystemRoot\System32\nvidia-smi.exe")) { $smi = "$env:SystemRoot\System32\nvidia-smi.exe" }
if (-not $smi) {
    Show-Message "کارت گرافیک NVIDIA پیدا نشد.`n`nاین برنامه فقط با کارت گرافیک NVIDIA (۸ گیگ حافظه یا بیشتر) کار می‌کنه. اگه داری، درایورش رو از سایت NVIDIA نصب کن و دوباره امتحان کن." "Warning"
    exit 1
}
$mem = [int](& $smi --query-gpu=memory.total --format=csv,noheader,nounits | Select-Object -First 1)
if ($mem -lt 7000) {
    Show-Message "حافظه‌ی کارت گرافیکت $mem مگابایته؛ برای این مدل حداقل ۸ گیگ لازمه. ممنون که خواستی کمک کنی!" "Warning"
    exit 1
}
$free = (Get-PSDrive ((Get-Item $Root).PSDrive.Name)).Free / 1GB
# what an earlier, unfinished first run already downloaded counts toward the space needed
$have = (Get-ChildItem "$Root\cache" -Recurse -File -ErrorAction SilentlyContinue | Measure-Object Length -Sum).Sum / 1GB
if ($free + $have -lt 10 -and -not (Test-Path "$Root\venv\Scripts\python.exe")) {
    Show-Message ("برای بار اول حدود ۱۰ گیگ جای خالی لازمه، ولی الان {0:N0} گیگ خالیه." -f $free) "Warning"
    exit 1
}

# 2. uv: one small program that fetches Python and the libraries into this folder
$uv = "$Root\uv\uv.exe"
if (-not (Test-Path $uv)) {
    Write-Host "Downloading uv (Python installer)..."
    $zip = "$Root\uv.zip"
    Invoke-WebRequest "https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-pc-windows-msvc.zip" -OutFile $zip
    Expand-Archive $zip "$Root\uv" -Force
    Remove-Item $zip
}

# 3. Latest code from GitHub (keeps the old copy if offline)
Write-Host "Checking for updates..."
try {
    $zip = "$Root\code.zip"
    Invoke-WebRequest "$Repo/archive/refs/heads/main.zip" -OutFile $zip
    Remove-Item "$Root\code-new" -Recurse -Force -ErrorAction SilentlyContinue
    Expand-Archive $zip "$Root\code-new" -Force
    Remove-Item $zip
    Remove-Item "$Root\code" -Recurse -Force -ErrorAction SilentlyContinue
    Move-Item (Get-ChildItem "$Root\code-new" | Select-Object -First 1).FullName "$Root\code"
    Remove-Item "$Root\code-new" -Recurse -Force
} catch {
    if (-not (Test-Path "$Root\code\volunteer\volunteer.py")) {
        Show-Message "دانلود برنامه از GitHub نشد. اینترنتت رو چک کن و دوباره امتحان کن." "Error"
        exit 1
    }
    Write-Host "Offline: using the copy already here."
}

# 4. Python 3.12 + PyTorch, all inside this folder
$env:UV_CACHE_DIR = "$Root\cache"
$env:UV_PYTHON_INSTALL_DIR = "$Root\python"
$env:HF_HOME = "$Root\hf"
$env:SIMORGH_SETTINGS = "$Root\settings.json"
$py = "$Root\venv\Scripts\python.exe"
if (-not (Test-Path $py)) {
    Write-Host "First run: downloading Python and PyTorch (a few GB). This can take a while..."
    & $uv venv --python 3.12 "$Root\venv"
    if ($LASTEXITCODE) { Show-Message "نصب پایتون نشد. اینترنتت رو چک کن و دوباره امتحان کن." "Error"; exit 1 }
}
# antivirus scanning freshly unpacked files can make a rename fail ("Access is denied"): try again
for ($try = 1; $try -le 4; $try++) {
    & $uv pip install --python $py -r "$Root\code\volunteer\requirements.txt"
    if (-not $LASTEXITCODE) { break }
    Write-Host "Install step failed (try $try of 4); trying again in 20 seconds..."
    Start-Sleep 20
}
if ($LASTEXITCODE) {
    Remove-Item "$Root\venv" -Recurse -Force -ErrorAction SilentlyContinue
    Show-Message "دانلود کتابخونه‌ها نصفه موند. دوباره روی فایل دوبارکلیک کن تا از نو شروع کنه." "Error"
    exit 1
}
# the downloaded packages are already installed: free the few GB their copies take
Remove-Item "$Root\cache" -Recurse -Force -ErrorAction SilentlyContinue

# 5. Start: the control page opens in the browser
Write-Host "Starting. The control page opens in your browser (http://127.0.0.1:8090). Keep this window open."
& $py "$Root\code\volunteer\volunteer.py"
