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

Integrity and release notes
  MANIFEST.sha256 (in this folder) lists sha256, byte size and relative path
  for every file: one per line, sorted by path, three columns separated by
  spaces. The manifest itself is not listed (it cannot hash itself), and the
  format is NOT sha256sum's two columns - do not pipe it into sha256sum -c.
  Check one file:    certutil -hashfile src\app\main.py SHA256
  Check the folder:  from the source repo, run
      python -m tools.night.make_release --verify <this folder>
    exit code 0 = every file matches; 1 = missing / changed / extra files,
    listed one by one. The check is read-only; it never writes a byte.
  build_info.json   version, commit, build time, file/byte counts, and
    zip_sha256 (the sha256 of the .zip this folder was unpacked from).
  RELEASE_NOTES.md  what changed in this version, plus the same check steps.
