On Error Resume Next
' wrapper: launch liveness.ps1 with NO console window. ASCII+CRLF only (wscript reads ANSI).
' 2026-10-24 ????"??????" -> ???????? powershell.exe ? Hidden=False,
' ? 30 ?????????? wscript ?? + -WindowStyle Hidden, ? backup_wrap.vbs ????
Set fso = CreateObject("Scripting.FileSystemObject")
dir = fso.GetParentFolderName(WScript.ScriptFullName)
Set sh = CreateObject("WScript.Shell")
sh.Run "powershell.exe -NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File """ & dir & "\liveness.ps1""", 0, False
If Err.Number <> 0 Then
    Set lg = fso.OpenTextFile(dir & "\data\logs\wrap_err.log", 8, True)
    lg.WriteLine Now & " liveness launch failed: " & Err.Number & " " & Err.Description
    lg.Close
End If
