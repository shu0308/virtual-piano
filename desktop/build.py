"""Build with Python + Pillow and the .NET Framework 4 compiler on Windows."""
import sys, os, subprocess, hashlib, shutil
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
from PIL import Image, ImageDraw

here = Path(__file__).resolve().parent
repo = here.parent
out = Path(sys.argv[2]).resolve()
source = Path(sys.argv[1]).resolve()
out.mkdir(exist_ok=True, parents=True)
os.chdir(out)
compiler = Path(os.environ['WINDIR']) / 'Microsoft.NET/Framework64/v4.0.30319/csc.exe'
image = Image.new('RGBA',(1024,1024))
pen = ImageDraw.Draw(image)
pen.rounded_rectangle((16,16,1008,1008),225,fill='#162039')
pen.rounded_rectangle((115,128,909,896),88,fill='#25375B')
for i in range(5):
    x=139+151*i
    pen.rounded_rectangle((x,248,x+140,848),28,fill='#89CEFF' if i==2 else '#F3F7FF')
for i in (1,2,4):
    x=133+151*i
    pen.rounded_rectangle((x-48,216,x+48,599),23,fill='#10182B')
pen.rounded_rectangle((446,173,579,196),11,fill='#89CEFF')
image.save('piano.ico',sizes=[(i,i) for i in (16,24,32,48,64,128,256)])

def compile_app(name,resource,setup=False):
    args=[str(compiler),'/nologo','/target:winexe','/platform:x64','/optimize+','/win32icon:piano.ico',
        '/r:System.IO.Compression.dll','/r:System.Windows.Forms.dll','/r:System.Drawing.dll',
        '/r:Microsoft.CSharp.dll','/resource:'+resource,'/out:'+name]
    if setup: args.append('/define:SETUP')
    subprocess.run(args+[str(here/'Desktop.cs')],check=True)

launcher='虚拟钢琴.exe'
setup='VirtualPiano-V8-Setup.exe'
portable='VirtualPiano-V8-Portable.zip'
with ZipFile(source) as base, ZipFile(portable,'w',ZIP_DEFLATED,compresslevel=4) as z:
    def read(n): return base.read('VirtualPiano/'+n)
    for info in base.infolist():
        if not info.filename.startswith('VirtualPiano/') or info.is_dir(): continue
        n=info.filename[len('VirtualPiano/'):]
        if not n.startswith(('runtime/','models/','assets/','config/','src/','docs/','scripts/')): continue
        if '__pycache__/' in n or n.endswith('.pyc'):continue
        if n.startswith('scripts/') and n not in ('scripts/vision_demo.py','scripts/bench_taps.py'): continue
        b=base.read(info)
        if n.startswith(('src/','scripts/','config/')): b=(repo/n).read_bytes()
        z.writestr('app/'+n,b)
    z.write('piano.ico','app/piano.ico')
    z.write(here/'start.py','app/start.py')
    lines=read('使用说明.txt').decode('utf-8-sig').splitlines()
    lines[0]='虚拟钢琴 V8    |    Windows 64 位桌面版'
    lines[7]=lines[7].replace('完整解压后双击 Start-Piano.bat。','')
    lines.insert(1,'''
快速开始
安装版从开始菜单或桌面打开“虚拟钢琴 V8”。免安装版先完整解压，再双击“虚拟钢琴.exe”，保留旁边的 app 文件夹。
想先体验，进入“自由练习”即可用鼠标或电脑键盘演奏。
使用纸键时，在主页按 F1 打开打印说明。打印后把纸压平，让四角标记全部入镜，进入演奏页，点击“开启纸键”和“标定琴键”。标定后先悬停，再抬指敲击。
安装版可在 Windows 设置 → 应用 → 已安装的应用中卸载。免安装版关闭后删除解压目录即可。
如果启动报错，可查看 %LOCALAPPDATA%\\VirtualPiano\\desktop.log。以下路径均相对于 app 文件夹。

操作说明'''.rstrip().replace('\n','\r\n'))
    z.writestr('使用说明.txt',('\r\n'.join(lines)+'\r\n').encode('utf-8-sig'))
    Path('files.txt').write_text('\n'.join(z.namelist()),'utf8')
    compile_app(launcher,'files.txt,files')
    z.write(launcher,launcher)
compile_app(setup,portable+',bundle',True)
with ZipFile(portable) as z:
    assert z.testzip() is None
    assert len(set(z.namelist()))==len(z.namelist())
    print(len(z.namelist()),sum(i.file_size for i in z.infolist()))
for f in (portable,setup):
    print(f, Path(f).stat().st_size,hashlib.sha256(Path(f).read_bytes()).hexdigest())
