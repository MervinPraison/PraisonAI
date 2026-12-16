; Optional clean uninstall hook for PraisonAI on Windows.
; Offers to remove the per-user Python environment, models, and cached
; recordings under $APPDATA\PraisonAI (~1 GB) so uninstalling does not leave
; orphaned data behind. Skipped automatically during silent (/S) uninstalls
; and interactive upgrades ($UpdateMode == 1).
!macro NSIS_HOOK_POSTUNINSTALL
  IfSilent praisonai_skip_data_cleanup
  StrCmp $UpdateMode "1" praisonai_skip_data_cleanup
  IfFileExists "$APPDATA\PraisonAI\*.*" 0 praisonai_skip_data_cleanup
  MessageBox MB_YESNO|MB_ICONQUESTION \
    "Remove PraisonAI user data ($APPDATA\PraisonAI), including the managed Python environment and cached recordings?" \
    IDNO praisonai_skip_data_cleanup
  RMDir /r "$APPDATA\PraisonAI"
  praisonai_skip_data_cleanup:
!macroend
