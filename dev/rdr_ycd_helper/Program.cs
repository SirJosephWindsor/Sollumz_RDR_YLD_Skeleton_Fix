// sz_rdr_ycd - Sollumz RDR animation helper.
//
//   sz_rdr_ycd ycd <in.ycd.xml> <out.ycd> [raw] codex=<dir>
//       Builds a game-ready clip dictionary from XML through the user's own CodeX
//       libraries (see YcdBuild.cs). Never touches the game.
//
//   sz_rdr_ycd toxml <in.ycd> <out.ycd.xml> codex=<dir>
//       Game .ycd to XML like CodeX's own export, but with the IncrementalFloat channels
//       decoded correctly (see YcdRead.cs): CodeX misreads a third of the game's rotations.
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

    // Main must not mention a CodeX type: those resolve when a method is compiled, which
    // would be before the resolver pointing at the user's CodeX folder is installed.
    static int Main(string[] args)
    {
        var plain = args.Where(a => !a.StartsWith("codex=", StringComparison.OrdinalIgnoreCase)).ToArray();
        CodeXFolder = args.Where(a => a.StartsWith("codex=", StringComparison.OrdinalIgnoreCase))
                          .Select(a => a.Substring(6).Trim('"')).FirstOrDefault();
        var command = plain.Length > 0 ? plain[0].ToLowerInvariant() : "";
        if (plain.Length < 3 || (command != "ycd" && command != "toxml") || string.IsNullOrEmpty(CodeXFolder))
        {
            Console.WriteLine("usage: sz_rdr_ycd ycd <in.ycd.xml> <out.ycd> [raw] codex=<dir>");
            Console.WriteLine("       sz_rdr_ycd toxml <in.ycd> <out.ycd.xml> codex=<dir>");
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
        if (args[0].ToLowerInvariant() == "toxml")
            return YcdRead.Run(Abs(args[1], cwd), Abs(args[2], cwd));
        bool raw = args.Length >= 4 && args[3].ToLowerInvariant() == "raw";
        return YcdBuild.Run(Abs(args[1], cwd), Abs(args[2], cwd), raw);
    }
}
