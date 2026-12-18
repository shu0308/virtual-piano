using System;
using System.IO;
using System.Text;
using System.Linq;
using System.Reflection;
using System.Diagnostics;
using System.Threading;
using System.Windows.Forms;
using System.Drawing;
using System.IO.Compression;
using Microsoft.Win32;


[assembly: AssemblyTitle("虚拟钢琴 V8")]
[assembly: AssemblyProduct("虚拟钢琴")]
[assembly: AssemblyVersion("8.0.0.0")]
class Desktop {
    const string Title="虚拟钢琴 V8", Exe="虚拟钢琴.exe";
    const string Key=@"Software\Microsoft\Windows\CurrentVersion\Uninstall\PianoTeam.VirtualPiano.V8";
    static string Local=Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData);
    static string HomeDir=Path.Combine(Local,"Programs","VirtualPianoV8");
    static string Folder=AppDomain.CurrentDomain.BaseDirectory.TrimEnd('\\');
    static string DesktopLink=Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.DesktopDirectory),Title+".lnk");
    static string MenuLink=Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.Programs),Title+".lnk");
    static string Log=Path.Combine(Local,"VirtualPiano","desktop.log");
    static bool Ask(string s) {
        return MessageBox.Show(s,Title,MessageBoxButtons.OKCancel,MessageBoxIcon.Information)==DialogResult.OK;
    }
    static void Fail(Exception e,bool quiet) {
        string detail=e.Message;
        try {
            Directory.CreateDirectory(Path.GetDirectoryName(Log));
            File.WriteAllText(Log,e.ToString(),Encoding.UTF8);
            detail=detail.Substring(0,Math.Min(240,detail.Length))+"\n\n详细信息保存在\n"+Log;
        } catch {}
        if(!quiet) MessageBox.Show(detail,Title,MessageBoxButtons.OK,MessageBoxIcon.Error);
    }
    static dynamic Shell() {return Activator.CreateInstance(Type.GetTypeFromProgID("WScript.Shell"));}
    static void Link(string path,string target,bool create) {
        if(!create && !File.Exists(path)) return;
        dynamic link=Shell().CreateShortcut(path);
        if(File.Exists(path) && !String.Equals((string)link.TargetPath,target,StringComparison.OrdinalIgnoreCase)) {
            if(create) throw new IOException("同名快捷方式已存在，请先将它改名。\n"+path);
            return;
        }
        if(!create) {File.Delete(path);return;}
        link.TargetPath=target;
        link.WorkingDirectory=Path.GetDirectoryName(target);
        link.Description=Title;
        link.IconLocation=target+",0";
        link.Save();
    }
    static string Safe(string dir,string name) {
        if(String.IsNullOrEmpty(name) || name.Contains(":") || name.Contains("..") || Path.IsPathRooted(name))
            throw new InvalidDataException(name);
        var path=Path.GetFullPath(Path.Combine(dir,name));
        if(!path.StartsWith(dir+"\\",StringComparison.OrdinalIgnoreCase)) throw new InvalidDataException(name);
        return path;
    }
#if SETUP
    static void Extract(string dir, Action<int> progress) {
        using(var stream=Assembly.GetExecutingAssembly().GetManifestResourceStream("bundle"))
        using(var data=new ZipArchive(stream,ZipArchiveMode.Read)) {
            long total=data.Entries.Sum(x=>x.Length), done=0;
            int last=-1;
            foreach(var entry in data.Entries) {
                var dest=Safe(dir,entry.FullName);
                Directory.CreateDirectory(Path.GetDirectoryName(dest));
                using(var output=File.Open(dest,FileMode.CreateNew,FileAccess.Write,FileShare.None))
                using(var input=entry.Open()) {
                    input.CopyTo(output);
                    if(output.Length!=entry.Length) throw new InvalidDataException(entry.FullName);
                }
                done+=entry.Length;
                int percent=(int)(done*100/total);
                if(last!=percent) progress(last=percent);
            }
        }
    }
    static void Install(bool shortcut,Action<int> progress,bool test) {
        string parent=Path.GetDirectoryName(HomeDir);
        Directory.CreateDirectory(parent);
        if(Directory.Exists(HomeDir)) throw new IOException("此位置已存在，请先从 Windows 设置卸载旧版或移走同名文件夹。\n"+HomeDir);
        string stage=Path.Combine(parent,"Piano-"+Guid.NewGuid().ToString("N"));
        string target=Path.Combine(HomeDir,Exe);
        bool moved=false,registered=false;
        try {
            Extract(stage,progress);
            Directory.Move(stage,HomeDir);
            moved=true;
            if(!test) {
                using(var reg=Registry.CurrentUser.CreateSubKey(Key)) {
                    registered=true;
                    reg.SetValue("DisplayName",Title);
                    reg.SetValue("DisplayVersion","8.0.0");
                    reg.SetValue("Publisher","虚拟钢琴课程设计小组");
                    reg.SetValue("DisplayIcon",target);
                    reg.SetValue("InstallLocation",HomeDir);
                    reg.SetValue("UninstallString","\""+target+"\" /uninstall");
                    reg.SetValue("NoModify",1);
                    reg.SetValue("NoRepair",1);
                    reg.SetValue("EstimatedSize",Directory.GetFiles(HomeDir,"*",SearchOption.AllDirectories).Sum(f=>(int)(new FileInfo(f).Length/1024+1)));
                }
            }
            Link(MenuLink,target,true);
            if(shortcut) Link(DesktopLink,target,true);
        } catch {
            if(registered) Registry.CurrentUser.DeleteSubKeyTree(Key,false);
            if(moved) {
                try {Link(MenuLink,target,false);Link(DesktopLink,target,false);}catch{}
                Directory.Delete(HomeDir,true);
            } else if(Directory.Exists(stage)) Directory.Delete(stage,true);
            throw;
        }
    }
    static int Setup() {
        var form=new Form {Text=Title+"  ·  安装",Icon=Icon.ExtractAssociatedIcon(Application.ExecutablePath),
            StartPosition=FormStartPosition.CenterScreen,FormBorderStyle=FormBorderStyle.FixedDialog,
            MaximizeBox=false,BackColor=Color.FromArgb(26,29,36),ForeColor=Color.White,
            Font=new Font("Microsoft YaHei UI",10),ClientSize=new Size(510,320),AutoScaleDimensions=new SizeF(96,96),AutoScaleMode=AutoScaleMode.Dpi};
        var label=new Label {Text="虚拟钢琴",Font=new Font(form.Font.FontFamily,22,FontStyle.Bold),Location=new Point(26,22),AutoSize=true};
        var info=new Label {Text="Windows 64 位   /   V8     ·     离线版\n\n仅为当前用户安装，约需 430 MB 磁盘空间。\n"+HomeDir,
            Location=new Point(30,85),Size=new Size(452,96),ForeColor=Color.FromArgb(208,219,237)};
        var check=new CheckBox {Text="创建桌面快捷方式",Location=new Point(31,187),Checked=true,AutoSize=true};
        var bar=new ProgressBar {Location=new Point(32,199),Size=new Size(446,10),Visible=false};
        var go=new Button {Text="安装",BackColor=Color.FromArgb(146,204,255),ForeColor=Color.Black,FlatStyle=FlatStyle.Flat,Location=new Point(337,248),Size=new Size(140,43)};
        var cancel=new Button {Text="取消",FlatStyle=FlatStyle.Flat,Location=new Point(213,248),Size=new Size(110,43)};
        form.Controls.AddRange(new Control[]{label,info,check,bar,go,cancel});
        bool ready=false,busy=false;
        form.FormClosing+=(s,e)=>{e.Cancel=busy;};
        cancel.Click+=(s,e)=>form.Close();
        go.Click+=(s,e)=>{
            if(ready) {Process.Start(Path.Combine(HomeDir,Exe));form.Close();return;}
            bool add=check.Checked;
            busy=true;check.Visible=false;bar.Visible=true;go.Enabled=cancel.Enabled=false;
            go.Text="正在安装";info.Text="正在准备运行环境、五指识别模型和纸键盘文件…";
            var worker=new System.ComponentModel.BackgroundWorker();
            worker.WorkerReportsProgress=true;
            worker.DoWork+=(a,b)=>Install(add,i=>worker.ReportProgress(i),false);
            worker.ProgressChanged+=(a,b)=>bar.Value=b.ProgressPercentage;
            worker.RunWorkerCompleted+=(a,b)=>{
                busy=false;
                if(b.Error!=null){Fail(b.Error,false);form.Close();return;}
                ready=true;go.Enabled=cancel.Enabled=true;go.Text="打开虚拟钢琴";cancel.Text="完成";
                label.Text="安装完成";info.Text="可以从开始菜单打开虚拟钢琴。\n\n进入主页后按 F1 查看打印说明。\n也可以直接用鼠标或电脑键盘试弹。";
            };
            worker.RunWorkerAsync();
        };
        Application.Run(form);
        return 0;
    }
#else
    static int Launch(bool check) {
        string app=Path.Combine(Folder,"app");
        string python=Path.Combine(app,@"runtime\python.exe");
        if(!File.Exists(python)||!File.Exists(Path.Combine(app,"start.py")))
            throw new IOException("缺少运行文件。请完整解压到本地文件夹，别单独移动启动程序。安装版请重新安装。");
        var psi=new ProcessStartInfo(python,"-E -s -B -X utf8 start.py"+(check?" --check":"")) {
            WorkingDirectory=app,UseShellExecute=false,CreateNoWindow=true,RedirectStandardError=true,StandardErrorEncoding=Encoding.UTF8};
        using(var p=Process.Start(psi)) {
            string error=p.StandardError.ReadToEnd();
            p.WaitForExit();
            if(p.ExitCode!=0)throw new Exception("无法正常运行，请检查运行文件是否完整。\n"+error);
        }
        return 0;
    }
    static void Remove(bool test) {
        if(!Directory.Exists(HomeDir)) throw new IOException("找不到安装目录。");
        var paths=new System.Collections.Generic.HashSet<string>(StringComparer.OrdinalIgnoreCase);
        using(var r=new StreamReader(Assembly.GetExecutingAssembly().GetManifestResourceStream("files"))) {
            string name;
            while((name=r.ReadLine())!=null)paths.Add(Safe(HomeDir,name));
        }
        paths.Add(Path.Combine(HomeDir,Exe));
        var folders=new System.Collections.Generic.HashSet<string>();
        foreach(string path in paths) {
            for(string d=Path.GetDirectoryName(path);d!=null && d.Length>=HomeDir.Length;d=Path.GetDirectoryName(d))
                if(folders.Add(d)&&Directory.Exists(d)&&(File.GetAttributes(d)&FileAttributes.ReparsePoint)!=0)
                    throw new IOException("安装目录含有链接，已取消卸载。");
        }
        foreach(var f in paths) if(File.Exists(f) && f!=Path.Combine(HomeDir,Exe))File.Delete(f);
        Link(DesktopLink,Path.Combine(HomeDir,Exe),false);
        Link(MenuLink,Path.Combine(HomeDir,Exe),false);
        File.Delete(Path.Combine(HomeDir,Exe));
        foreach(var d in folders.OrderByDescending(s=>s.Length))
            if(Directory.Exists(d)&&!Directory.EnumerateFileSystemEntries(d).Any())Directory.Delete(d);
        if(!test) Registry.CurrentUser.DeleteSubKeyTree(Key,false);
    }
#endif
    [STAThread] static int Main(string[] args) {
        Application.EnableVisualStyles();
        string arg=args.FirstOrDefault()??"";
        bool test=arg=="/check";
        try {
            if(!Environment.Is64BitOperatingSystem)throw new Exception("请使用 64 位 Windows 系统。");
#if SETUP
            return Setup();
#else
            if(arg=="/check")return Launch(true);
            bool owner;
            using(var guard=new Mutex(true,@"Local\PianoTeamV8Desktop",out owner)) {
                if(!owner){MessageBox.Show("虚拟钢琴已经打开，请先返回原窗口或关闭它。",Title);return 1;}
                if(arg=="/uninstall" && String.Equals(Folder,HomeDir,StringComparison.OrdinalIgnoreCase)) {
                    {
                        string tmp=Path.Combine(Path.GetTempPath(),"PianoRemove-"+Guid.NewGuid().ToString("N")+".exe");
                        File.Copy(Application.ExecutablePath,tmp);
                        guard.ReleaseMutex();
                        Process.Start(tmp,"/finish "+Process.GetCurrentProcess().Id);
                    }
                } else if(arg=="/finish" && args.Length==2) {
                    int pid=int.Parse(args[1]);
                    try {using(var p=Process.GetProcessById(pid))p.WaitForExit(6000);} catch(ArgumentException){}
                    if(!Ask("卸载虚拟钢琴并移除快捷方式？\n打印提醒偏好将保留。")) return 0;
                    Remove(false);
                    MessageBox.Show("虚拟钢琴已卸载。",Title);
                } else return Launch(false);
                return 0;
            }
#endif
        } catch(Exception e) {Fail(e,test);return 1;}
    }
}
