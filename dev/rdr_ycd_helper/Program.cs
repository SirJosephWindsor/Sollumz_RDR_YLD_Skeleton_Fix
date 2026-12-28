// sz_rdr_ycd - Sollumz RDR helper for animations, navmeshes and loose files.
//
//   sz_rdr_ycd ycd <in.ycd.xml> <out.ycd> [raw] codex=<dir>
//       Builds a game-ready clip dictionary from XML through the user's own CodeX
//       libraries (see YcdBuild.cs). Never touches the game.
//
//   sz_rdr_ycd toxml <in.ycd> <out.ycd.xml> codex=<dir>
//       Game .ycd to XML like CodeX's own export, but with the IncrementalFloat channels
//       decoded correctly (see YcdRead.cs): CodeX misreads a third of the game's rotations.
//
//   sz_rdr_ycd ynv <in.ynv.xml> <out.ynv> codex=<dir>
//       Builds a navmesh from XML (see YnvBuild.cs).
//
//   sz_rdr_ycd build <list file> codex=<dir>
//       Game .ydd/.ydr/.yft/.yld/.ybn from exported XML (see BuildFiles.cs).
//
//   sz_rdr_ycd grab <out dir> <list file> codex=<dir> game=<dir>
//       Clip dictionaries from the game's archives to XML, one archive path per line of
//       <list file> (see Grab.cs).
//
//   sz_rdr_ycd xml <out dir> <list file> codex=<dir>
//       Loose game files to XML, one path per line of <list file> (see LooseXml.cs).
//
// Prints "OK ..." or "ERROR ..."; exit code 0 on success.
using System;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using Console = System.Console;

static class Program
{
    static string CodeXFolder;
    static string GameFolder;

    // Main must not mention a CodeX type: those resolve when a method is compiled, which
    // would be before the resolver pointing at the user's CodeX folder is installed.
    static int Main(string[] args)
    {
        var plain = args.Where(a => !a.StartsWith("game=", StringComparison.OrdinalIgnoreCase)
                                 && !a.StartsWith("codex=", StringComparison.OrdinalIgnoreCase)).ToArray();
        CodeXFolder = args.Where(a => a.StartsWith("codex=", StringComparison.OrdinalIgnoreCase))
                          .Select(a => a.Substring(6).Trim('"')).FirstOrDefault();
        GameFolder = args.Where(a => a.StartsWith("game=", StringComparison.OrdinalIgnoreCase))
                         .Select(a => a.Substring(5).Trim('"')).FirstOrDefault();
        var command = plain.Length > 0 ? plain[0].ToLowerInvariant() : "";
        if (plain.Length < (command == "build" ? 2 : 3) || (command != "build" && command != "ycd" && command != "toxml" && command != "ynv" && command != "xml" && command != "grab") || string.IsNullOrEmpty(CodeXFolder))
        {
            Console.WriteLine("usage: sz_rdr_ycd ycd <in.ycd.xml> <out.ycd> [raw] codex=<dir>");
            Console.WriteLine("       sz_rdr_ycd toxml <in.ycd> <out.ycd.xml> codex=<dir>");
            Console.WriteLine("       sz_rdr_ycd ynv <in.ynv.xml> <out.ynv> codex=<dir>");
            Console.WriteLine("       sz_rdr_ycd build <list file> codex=<dir>");
            Console.WriteLine("       sz_rdr_ycd xml <out dir> <list file> codex=<dir>");
            Console.WriteLine("       sz_rdr_ycd grab <out dir> <list file> codex=<dir> game=<dir>");
            return 1;
        }
        if (!File.Exists(Path.Combine(CodeXFolder, "CodeX.Games.RDR2.dll")))
        {
            Console.WriteLine("ERROR no CodeX.Games.RDR2.dll in " + CodeXFolder);
            return 3;
        }
        AppDomain.CurrentDomain.AssemblyResolve += (s, e) =>
        {
            var dll = Path.Combine(CodeXFolder, new AssemblyName(e.Name).Name + ".dll");
            return File.Exists(dll) ? Assembly.LoadFrom(dll) : null;
        };
        SetDllDirectory(CodeXFolder);
        var cwd = Directory.GetCurrentDirectory();
        Directory.SetCurrentDirectory(CodeXFolder);   // CodeX loads its native helpers from here
        try
        {
            return Run(plain, cwd);
        }
        catch (Exception ex)
        {
            Console.WriteLine("ERROR " + ex.GetType().Name + ": " + ex.Message);
            return 2;
        }
    }

    [DllImport("kernel32", CharSet = CharSet.Unicode, SetLastError = true)]
    static extern bool SetDllDirectory(string path);

    static string Abs(string path, string cwd) => Path.IsPathRooted(path) ? path : Path.Combine(cwd, path);

    [MethodImpl(MethodImplOptions.NoInlining)]
    static int Run(string[] args, string cwd)
    {
        if (args[0].ToLowerInvariant() == "build")
            return BuildFiles.Run(Abs(args[1], cwd));
        if (args[0].ToLowerInvariant() == "toxml")
            return YcdRead.Run(Abs(args[1], cwd), Abs(args[2], cwd));
        if (args[0].ToLowerInvariant() == "ynv")
            return YnvBuild.Run(Abs(args[1], cwd), Abs(args[2], cwd));
        if (args[0].ToLowerInvariant() == "grab")
            return Grab.Run(GameFolder, Abs(args[1], cwd), Abs(args[2], cwd));
        if (args[0].ToLowerInvariant() == "xml")
            return LooseXml.Run(Abs(args[1], cwd), Abs(args[2], cwd));
        bool raw = args.Length >= 4 && args[3].ToLowerInvariant() == "raw";
        return YcdBuild.Run(Abs(args[1], cwd), Abs(args[2], cwd), raw);
    }
}
