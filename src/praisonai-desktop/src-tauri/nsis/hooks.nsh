; Windows installer/uninstaller hooks for PraisonAI Desktop.
;
; 1. Post-install: register $INSTDIR\bin (containing praisonai-desktop.cmd,
;    separate from $INSTDIR\praisonai-desktop.exe so PATHEXT never shadows it)
;    in HKCU\Environment\Path using .NET Registry API (preserving REG_EXPAND_SZ
;    and arbitrary PATH length without third-party NSIS plugins).
; 2. Post-uninstall: offer to remove user data ($APPDATA\PraisonAI) on
;    interactive non-upgrade uninstall, then remove $INSTDIR\bin from User PATH
;    on any non-upgrade uninstall (including silent /S).

!macro NSIS_HOOK_POSTINSTALL
  Push $0
  Push $1
  System::Call 'Kernel32::SetEnvironmentVariable(t "PRAISONAI_BIN_DIR", t "$INSTDIR\bin")'
  nsExec::ExecToStack `powershell.exe -NoProfile -NonInteractive -Command "$$b=$$env:PRAISONAI_BIN_DIR; if(-not $$b){exit 0}; $$k=[Microsoft.Win32.Registry]::CurrentUser.CreateSubKey('Environment'); if(-not $$k){exit 0}; $$cur=[string]$$k.GetValue('Path','',[Microsoft.Win32.RegistryValueOptions]::DoNotExpandEnvironmentNames); $$parts=@($$cur -split ';' | Where-Object { $$_ -and ($$_.TrimEnd('\') -ine $$b.TrimEnd('\')) }); $$parts+=$$b; $$k.SetValue('Path',($$parts -join ';'),[Microsoft.Win32.RegistryValueKind]::ExpandString); $$k.Close()"`
  Pop $0
  Pop $1
  Pop $1
  Pop $0
  SendMessage 0xffff 0x1a 0 "STR:Environment" /TIMEOUT=5000
!macroend

!macro NSIS_HOOK_POSTUNINSTALL
  IfSilent praisonai_skip_data_cleanup
  StrCmp $UpdateMode "1" praisonai_skip_data_cleanup
  IfFileExists "$APPDATA\PraisonAI\*.*" 0 praisonai_skip_data_cleanup
  MessageBox MB_YESNO|MB_ICONQUESTION \
    "Remove PraisonAI user data ($APPDATA\PraisonAI), including the managed Python environment and cached recordings?" \
    IDNO praisonai_skip_data_cleanup
  RMDir /r "$APPDATA\PraisonAI"
  praisonai_skip_data_cleanup:

  StrCmp $UpdateMode "1" praisonai_skip_path_cleanup
  Push $0
  Push $1
  System::Call 'Kernel32::SetEnvironmentVariable(t "PRAISONAI_BIN_DIR", t "$INSTDIR\bin")'
  nsExec::ExecToStack `powershell.exe -NoProfile -NonInteractive -Command "$$b=$$env:PRAISONAI_BIN_DIR; if(-not $$b){exit 0}; $$k=[Microsoft.Win32.Registry]::CurrentUser.OpenSubKey('Environment',$$true); if(-not $$k){exit 0}; $$cur=[string]$$k.GetValue('Path','',[Microsoft.Win32.RegistryValueOptions]::DoNotExpandEnvironmentNames); $$parts=@($$cur -split ';' | Where-Object { $$_ -and ($$_.TrimEnd('\') -ine $$b.TrimEnd('\')) }); $$k.SetValue('Path',($$parts -join ';'),[Microsoft.Win32.RegistryValueKind]::ExpandString); $$k.Close()"`
  Pop $0
  Pop $1
  Pop $1
  Pop $0
  SendMessage 0xffff 0x1a 0 "STR:Environment" /TIMEOUT=5000
  praisonai_skip_path_cleanup:
!macroend
