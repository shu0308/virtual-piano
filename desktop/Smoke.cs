// Run from the build output directory. No registration or real shortcuts.
using System;
using System.IO;
using System.Diagnostics;
using System.Reflection;
class Smoke {
    static BindingFlags flags=BindingFlags.Static | BindingFlags.NonPublic;
    static Type Load(string file,string root) {
        var type=Assembly.Load(File.ReadAllBytes(file)).GetType("Desktop");
        type.GetField("HomeDir",flags).SetValue(null,root);
        type.GetField("MenuLink",flags).SetValue(null,root+"-menu.lnk");
        type.GetField("DesktopLink",flags).SetValue(null,root+".lnk");
        return type;
    }
    [STAThread] static int Main() {
        try {
            var root=Path.Combine(Directory.GetCurrentDirectory(),"试装 "+Guid.NewGuid().ToString("N").Substring(0,8));
            Console.WriteLine(root);
            var setup=Load("VirtualPiano-V8-Setup.exe",root);
            setup.GetMethod("Install",flags).Invoke(null,new object[]{true,new Action<int>(i=>{}),true});
            string exe=Path.Combine(root,"虚拟钢琴.exe");
            dynamic shell=Activator.CreateInstance(Type.GetTypeFromProgID("WScript.Shell"));
            foreach(var f in new[]{root+".lnk",root+"-menu.lnk"}) {
                if(!File.Exists(f)||!String.Equals((string)shell.CreateShortcut(f).TargetPath,exe,StringComparison.OrdinalIgnoreCase))
                    throw new Exception("Shortcut failed");
            }
            Console.WriteLine("Extract and links OK");
            using(var p=Process.Start(exe,"/check")) {
                if(!p.WaitForExit(90000)||p.ExitCode!=0) throw new Exception("Desktop startup failed");
            }
            Console.WriteLine("Launch OK");
            string keep=Path.Combine(root,"test-user-file.txt");
            File.WriteAllText(keep,"user");
            var launcher=Load(exe,root);
            launcher.GetMethod("Remove",flags).Invoke(null,new object[]{true});
            if(!File.Exists(keep)||Directory.GetFileSystemEntries(root).Length!=1||File.Exists(root+".lnk")||File.Exists(root+"-menu.lnk"))
                throw new Exception("Uninstall failed");
            File.Delete(keep);
            Directory.Delete(root);
            Console.WriteLine("Removal and file preservation OK");
            return 0;
        }catch(Exception ex){Console.WriteLine(ex);return 1;}
    }
}