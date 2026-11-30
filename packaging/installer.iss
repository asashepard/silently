; Inno Setup 6 script for Silently Desktop (Windows)

#define MyAppName "Silently"
#ifndef MyAppVersion
  #define MyAppVersion "0.1.0"
#endif
#define MyAppPublisher "Sediment Labs, Inc."
#define MyAppURL "https://silently.sh"
#define MyAppExeName "Silently.exe"

[Setup]
AppId={{8F6D3C1E-7A42-4B9E-9A51-5F2B8E1C4D90}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppPublisher={#MyAppPublisher}
AppPublisherURL={#MyAppURL}
AppSupportURL=https://github.com/asashepard/silently
AppUpdatesURL=https://github.com/asashepard/silently/releases
DefaultDirName={autopf}\{#MyAppName}
DefaultGroupName={#MyAppName}
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
OutputDir=..\dist
OutputBaseFilename=Silently-Setup
SetupIconFile=..\assets\silently.ico
UninstallDisplayIcon={app}\{#MyAppExeName}
Compression=lzma2/normal
SolidCompression=yes
WizardStyle=modern
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
CloseApplications=yes
CloseApplicationsFilter=*.exe,*.dll,*.pyd
RestartApplications=no

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"

[InstallDelete]
Type: filesandordirs; Name: "{app}\_internal"

[Files]
Source: "..\dist\Silently\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"
Name: "{autodesktop}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#MyAppExeName}"; Description: "{cm:LaunchProgram,{#StringChange(MyAppName, '&', '&&')}}"; Flags: nowait postinstall skipifsilent
Filename: "{app}\{#MyAppExeName}"; Parameters: "{code:GetRelaunchParams}"; Flags: nowait; Check: IsSilentRelaunch

[Code]
function IsSilentRelaunch(): Boolean;
var
  Tail: String;
begin
  Tail := LowerCase(GetCmdTail);
  Result := WizardSilent and ((Pos('--relaunch', Tail) > 0) or (Pos('/relaunch', Tail) > 0));
end;

function GetRelaunchParams(Param: String): String;
var
  I: Integer;
  S, Low: String;
begin
  Result := '';
  for I := 1 to ParamCount do
  begin
    S := ParamStr(I);
    Low := LowerCase(S);
    if Pos('--relaunch-port=', Low) = 1 then
      Result := '--port ' + Copy(S, Length('--relaunch-port=') + 1, MaxInt);
  end;
end;
