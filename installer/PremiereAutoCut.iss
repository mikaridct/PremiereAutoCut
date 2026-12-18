; Premiere Auto-Cut Builder v6.8 - Smart Online Installer (Inno Setup 6)
#define MyAppName "CLICK Auto-Cut"
#define MyAppVersion "6.8.0"
#define MyAppExe "run.bat"

[Setup]
AppId={{8F3B4D1E-52C7-4A9E-B1D6-9E04C2F67A67}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppVerName={#MyAppName} v{#MyAppVersion}
DefaultDirName={localappdata}\PremiereAutoCut
DefaultGroupName={#MyAppName}
DisableWelcomePage=no
DisableDirPage=no
UsePreviousAppDir=no
AppendDefaultDirName=yes
AlwaysShowDirOnReadyPage=yes
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
ArchitecturesAllowed=x64
ArchitecturesInstallIn64BitMode=x64
OutputDir=..\Output
OutputBaseFilename=PremiereAutoCut_Setup
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
SetupLogging=yes
UninstallDisplayName={#MyAppName} v{#MyAppVersion}
#if VER >= 0x06070000
RedirectionGuard=no
#endif


[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "Create a &desktop shortcut"; GroupDescription: "Additional icons:"

[Files]
Source: "..\src\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\{#MyAppName}"; Filename: "{app}\{#MyAppExe}"; WorkingDir: "{app}"
Name: "{group}\Setup Guide (Google Drive & Firefox)"; Filename: "{app}\Setup_Guide.html"
Name: "{group}\Open PremiereAutoCut Folder"; Filename: "{app}"
Name: "{group}\Repair or Finish Setup"; Filename: "{app}\repair_setup.bat"; WorkingDir: "{app}"
Name: "{group}\Uninstall {#MyAppName}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\{#MyAppName}"; Filename: "{app}\{#MyAppExe}"; WorkingDir: "{app}"; Tasks: desktopicon

[Run]
Filename: "{sys}\WindowsPowerShell\v1.0\powershell.exe"; \
  Parameters: "-NoProfile -ExecutionPolicy Bypass -File ""{app}\install_deps.ps1"""; \
  WorkingDir: "{app}"; \
  StatusMsg: "Installing Python 3.11, PyTorch CUDA, FFmpeg, Ollama & qwen2.5:7b (check the setup console window for live progress)..."; \
  Flags: waituntilterminated
Filename: "{app}\Setup_Guide.html"; \
  Description: "Open Setup Guide (Google Drive API & Firefox YouTube instructions)"; \
  Flags: postinstall shellexec skipifsilent
Filename: "{app}\{#MyAppExe}"; \
  Description: "Launch {#MyAppName}"; \
  WorkingDir: "{app}"; \
  Flags: postinstall nowait skipifsilent unchecked

[UninstallDelete]
Type: filesandordirs; Name: "{app}\venv"
Type: filesandordirs; Name: "{app}\python"
Type: filesandordirs; Name: "{app}\bin"
Type: filesandordirs; Name: "{app}\__pycache__"
Type: files; Name: "{app}\install_ok.flag"
Type: files; Name: "{app}\torch_constraints.txt"
Type: files; Name: "{app}\install_log.txt"

[Code]
function CheckRtxGpu(var DetectedInfo: string; var HasNvidiaSmi: Boolean): Boolean;
var
  ResultCode: Integer;
  OutFile: string;
  EscOut: string;
  Lines: TArrayOfString;
  I: Integer;
  LineText: string;
  PSArgs: string;
  OldRedir: Boolean;
begin
  Result := False;
  HasNvidiaSmi := False;
  DetectedInfo := '';
  OutFile := ExpandConstant('{tmp}\gpu_check.txt');
  DeleteFile(OutFile);
  EscOut := OutFile;
  StringChangeEx(EscOut, '''', '''''', True);

  PSArgs :=
    '-NoProfile -ExecutionPolicy Bypass -Command "' +
    '$smi = $null; ' +
    'if (Test-Path ''C:\Windows\System32\nvidia-smi.exe'') { $smi = ''C:\Windows\System32\nvidia-smi.exe'' } ' +
    'elseif (Test-Path ''C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe'') { $smi = ''C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe'' }; ' +
    '$g = @(); ' +
    'if ($smi) { ' +
    '  try { $g += (& $smi --query-gpu=name --format=csv,noheader 2>$null) } catch {}; ' +
    '  ''SMI=1'' | Set-Content -LiteralPath ''' + EscOut + ''' -Encoding ASCII; ' +
    '} else { ' +
    '  ''SMI=0'' | Set-Content -LiteralPath ''' + EscOut + ''' -Encoding ASCII; ' +
    '}; ' +
    'if ($g.Count -eq 0) { ' +
    '  try { $g += (Get-CimInstance Win32_VideoController | Select-Object -ExpandProperty Name) } catch {} ' +
    '}; ' +
    '($g | Where-Object { $_ -and $_.Trim().Length -gt 0 } | ForEach-Object { $_.Trim() } | Select-Object -Unique) | Add-Content -LiteralPath ''' + EscOut + ''' -Encoding ASCII"';

  OldRedir := False;
  if IsWin64 then
    OldRedir := EnableFsRedirection(False);
  try
    if Exec(ExpandConstant('{sys}\WindowsPowerShell\v1.0\powershell.exe'), PSArgs, '', SW_HIDE, ewWaitUntilTerminated, ResultCode) then
    begin
      if LoadStringsFromFile(OutFile, Lines) then
      begin
        for I := 0 to GetArrayLength(Lines) - 1 do
        begin
          LineText := Trim(Lines[I]);
          if LineText = 'SMI=1' then
            HasNvidiaSmi := True
          else if LineText = 'SMI=0' then
            HasNvidiaSmi := False
          else if LineText <> '' then
          begin
            if DetectedInfo <> '' then
              DetectedInfo := DetectedInfo + #13#10;
            DetectedInfo := DetectedInfo + '  - ' + LineText;
            if Pos('RTX', UpperCase(LineText)) > 0 then
              Result := True;
          end;
        end;
      end;
    end;
  finally
    if IsWin64 then
      EnableFsRedirection(OldRedir);
  end;

  if DetectedInfo = '' then
    DetectedInfo := '  - None detected';
  DeleteFile(OutFile);
end;

function InitializeSetup(): Boolean;
var
  HasRtx: Boolean;
  HasSmi: Boolean;
  GpuText: string;
begin
  Result := True;
  HasRtx := CheckRtxGpu(GpuText, HasSmi);

  if not HasRtx then
  begin
    MsgBox(
      'NVIDIA RTX GPU Required' + #13#10 + #13#10 +
      'Premiere Auto-Cut Builder requires an NVIDIA RTX GPU (RTX 20 / 30 / 40 / 50 or RTX A-series) with NVIDIA drivers installed.' + #13#10 + #13#10 +
      'Detected GPU(s) on this PC:' + #13#10 +
      GpuText + #13#10 + #13#10 +
      'Installation cannot continue.',
      mbCriticalError,
      MB_OK
    );
    Result := False;
    exit;
  end;

  if not HasSmi then
  begin
    if MsgBox(
      'RTX GPU Detected - NVIDIA Driver Check' + #13#10 + #13#10 +
      'Detected GPU(s):' + #13#10 +
      GpuText + #13#10 + #13#10 +
      'nvidia-smi.exe was not found. Please make sure the latest NVIDIA Studio or Game Ready driver is installed before running the app.' + #13#10 + #13#10 +
      'Continue installing anyway?',
      mbConfirmation,
      MB_YESNO
    ) <> IDYES then
    begin
      Result := False;
      exit;
    end;
  end;
end;

function NextButtonClick(CurPageID: Integer): Boolean;
var
  TargetDir: string;
  UpperDir: string;
begin
  Result := True;
  if CurPageID = wpSelectDir then
  begin
    TargetDir := WizardDirValue;
    UpperDir := UpperCase(TargetDir);
    if (Pos(':\PROGRAM FILES', UpperDir) > 0) or (Pos(':\WINDOWS', UpperDir) > 0) then
    begin
      MsgBox(
        'Please choose a user-writable folder (for example D:\PremiereAutoCut or C:\PremiereAutoCut).' + #13#10 + #13#10 +
        'Installing inside Program Files or Windows blocks the app from saving settings, logs, and Google Drive credentials.',
        mbError,
        MB_OK
      );
      Result := False;
    end;
  end;
end;
