# Windows 桌面发行版

基于 b03fe02。现有游戏功能、音频、标定和触键策略保持不变。桌面入口通过 .NET Framework 启动内置 Python，使用独立工作目录，隐藏控制台并在失败时提供日志位置。窗口和任务栏共用琴键图标。

## 使用

- 安装版运行 VirtualPiano-V8-Setup.exe。默认安装在当前用户的 %LOCALAPPDATA%\Programs\VirtualPianoV8，添加开始菜单入口，可选桌面快捷方式。关闭程序后可从系统设置的“已安装的应用”卸载。重装前先卸载旧版。卸载保留打印提醒偏好、日志及安装清单外的文件。
- 便携版完整解压 VirtualPiano-V8-Portable.zip，双击“虚拟钢琴.exe”。请将 app 文件夹和启动程序放在一起。便携版不用注册或卸载。
- 内含运行环境、手部定位及触纸模型、A3 和双页 A4 打印文件。首次启动点击打印引导，之后在主页按 F1。只用电脑键鼠时无需打开摄像头。
- 运行环境为 Windows 10/11 x64 和 .NET Framework 4.8。未做发布者代码签名。

## 构建与检查

在源码仓库根目录执行。构建机需要 Python、Pillow 和 Windows 自带的 .NET Framework 4 编译器。使用本项目已有的 V8 多帧版压缩包作为离线运行库、模型和资源来源，代码和配置从当前仓库读取。输出指定到新的构建目录，勿在开发源码中打包运行环境。

```powershell
python -B -X utf8 desktop\build.py ..\VirtualPiano-V8-MultiFrame.zip ..\V8-build
Set-Location ..\V8-build
& "$env:WINDIR\Microsoft.NET\Framework64\v4.0.30319\csc.exe" /nologo /platform:x64 /r:Microsoft.CSharp.dll /out:Smoke.exe ..\virtual-piano-v8-git\desktop\Smoke.cs
.\Smoke.exe
```

只分发名称带 VirtualPiano-V8- 的两个产物之一。输出目录中的中文 exe 是编译中间文件，不能单独运行。Smoke 测试在唯一的临时子目录检查安装包释放、快捷方式、界面渲染、五指网络加载和卸载清理。不写实际用户的安装注册项，不打开摄像头和麦克风。正式分发前还应在目标机器验证设备权限、实机演奏及 Windows 设置中的卸载入口。
