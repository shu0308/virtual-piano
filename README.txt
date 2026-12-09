Windows x64 portable edition
Extract all files, then double-click Start-Piano.bat.
For paper keys, print docs/keyboard-a3.pdf on A3 at 100%.

Settings (key offset, view mode, metronome, last song) are saved to
config\user.json next to this file, so they travel with the folder.
Delete that file to restore factory defaults (or use the Diagnostics
page: "恢复默认设置").

Troubleshooting
  SelfCheck.bat        check this machine (python/deps/model/config/charts/font)
  SelfCheck.bat --camera  also probe the camera once (reads one frame, saves nothing)
  Start-Piano.bat --version  print version, build time and key paths
  Start-Piano.bat --selfcheck  same checks as SelfCheck.bat, then exit

Version and build info live in build_info.json next to this file.
