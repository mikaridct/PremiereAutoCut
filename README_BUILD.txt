Premiere Auto-Cut Builder v6.8 - Installer Build Kit
====================================================

How to build PremiereAutoCut_Setup.exe on your Windows PC:
1. Extract this ZIP into a clean folder (e.g. C:\PremiereAutoCut_Build\).
2. Make sure Inno Setup 6 is installed (winget install -e --id JRSoftware.InnoSetup).
3. Double-click build_installer.bat.
4. Share Output\PremiereAutoCut_Setup.exe!

What changed in v6.8:
- Fixed PowerShell 5.1 parse crash caused by UTF-8 em-dash characters in install_deps.ps1.
- Fixed PowerShell 5.1 stderr false-terminating errors with uv/pip/ollama.
- Always shows the "Select Destination Location" page so you can pick any drive/folder.
- Uses Windows curl.exe --progress-bar for fast, visible download progress.
- Fixed build_installer.bat syntax error when ISCC.exe is missing.
