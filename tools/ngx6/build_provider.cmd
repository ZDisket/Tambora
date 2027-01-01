@echo off
setlocal EnableExtensions DisableDelayedExpansion
pushd "%~dp0" || exit /b 1
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
set "ROOT="
if not exist "%VSWHERE%" goto noVS
for /f "usebackq delims=" %%V in (`"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "ROOT=%%V"
if not defined ROOT goto noVS
call "%ROOT%\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 goto noVS
if not defined VULKAN_INCLUDE set "VULKAN_INCLUDE=%~dp0..\..\third_party\vulkan_headers"
if not exist "%VULKAN_INCLUDE%\vulkan\vulkan.h" if defined VULKAN_SDK set "VULKAN_INCLUDE=%VULKAN_SDK%\Include"
if not exist "%VULKAN_INCLUDE%\vulkan\vulkan.h" (
    echo Set VULKAN_INCLUDE to the directory containing vulkan\vulkan.h
    exit /b 1
)
set "OPTS=/nologo /MT /std:c++17 /EHsc /O2 /W3 /utf-8 /DNOMINMAX /DWIN32_LEAN_AND_MEAN /DUNICODE /D_UNICODE"
set "LIBS=nvsdk_ngx_s.lib advapi32.lib user32.lib shell32.lib ole32.lib wintrust.lib crypt32.lib version.lib shlwapi.lib"
if /I "%~1"=="probe" (
    cl %OPTS% /I"%VULKAN_INCLUDE%" ngx_probe.cpp %LIBS% /Fe:ngx_probe.exe /link /INCREMENTAL:NO
) else (
    cl %OPTS% /I"%VULKAN_INCLUDE%" /LD ngx_provider.cpp %LIBS% /Fe:tb_ngx6.dll /link /INCREMENTAL:NO /OPT:REF /OPT:ICF
)
set "RC=%errorlevel%"
popd
exit /b %RC%
:noVS
echo Install Visual Studio with x64 C++ tools and the Windows SDK.
exit /b 1
