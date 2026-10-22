On Error Resume Next
' wrapper: launch check_system.ps1 located beside this file. ASCII+CRLF only (wscript reads ANSI).
Set fso = CreateObject("Scripting.FileSystemObject")
dir = fso.GetParentFolderName(WScript.ScriptFullName)
Set sh = CreateObject("WScript.Shell")
sh.Run "powershell.exe -NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File """ & dir & "\check_system.ps1""", 0, False
If Err.Number <> 0 Then
    Set lg = fso.OpenTextFile(dir & "\data\logs\wrap_err.log", 8, True)
    lg.WriteLine Now & " launch failed: " & Err.Number & " " & Err.Description
    lg.Close
End If
