// sz_rdr_textures - Sollumz RDR texture helper.
//
// Reads RDR2's archives through the user's own CodeX install (only its read API:
// Init, enumerate, ExtractFile, LoadTexturePack, ConvertToXml - never anything that
// writes to the game) and does two jobs:
//
//   sz_rdr_textures index <out.tsv> codex=<dir>
//       Lists the textures inside every ped clothing texture dictionary
//       (metaped_textures*.rpf, component_textures*.rpf), one line per .ytd:
//       <archive path>\t<texture>,<texture>,...    Used to build rdr_data/rdr_textures.json.xz.
//
//   sz_rdr_textures scan <path regex> <out.tsv> codex=<dir>
//       Same listing for every .ytd whose archive path matches the regex (research use).
//
//   sz_rdr_textures fetch <cache dir> <list file> codex=<dir>
//       Exports the .ytd files listed in <list file> (one archive path per line) and puts
//       every texture they contain into <cache dir> as <texture>.dds - or, for a line
//       "<archive path>	<texture>,<texture>", only those textures. Prints
//       "OK <texture>" / "FAIL <path> <reason>" lines.
//
//   sz_rdr_textures files <out dir> <list file> codex=<dir>
//       Exports the archive files listed in <list file> (one archive path per line, e.g.
//       cloth .yld) as CodeX XML, each into its own folder <out dir>\<key>\<name>.xml so
//       copies of the same file from different packs never overwrite each other. <key> is
//       the line's position in the list. Prints "OK <path>\t<written file>" / "FAIL ..." lines.
//
//   sz_rdr_textures serve - codex=<dir>
//       Stays open so the archives are opened only once: reads "fetch<TAB>dir<TAB>list file" or
//       "files<TAB>dir<TAB>list file" lines from stdin, answers each with its lines and then
//       "@@END <code>". Prints "@@READY" once the game is open; ends when stdin closes.
//
// The game folder comes from game=<dir> when given (the add-on finds it), otherwise from
// CodeX's own settings (RDR2.GameFolder in CodeX.Settings.ini).
using System;
using System.Collections;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using CodeX.Core.Engine;
using CodeX.Games.RDR2;
using CodeX.Games.RDR2.RPF8;
using Console = System.Console;

static class Program
{
    static string CodeXFolder;
    static string GameFolderArg;

    // Main must not mention a CodeX type: those resolve when a method is compiled, which
    // would be before the resolver pointing at the user's CodeX folder is installed.
    static int Main(string[] args)
    {
        var plain = args.Where(a => !a.StartsWith("codex=", StringComparison.OrdinalIgnoreCase)
                                 && !a.StartsWith("game=", StringComparison.OrdinalIgnoreCase)).ToArray();
        Console.OutputEncoding = new System.Text.UTF8Encoding(false);
        GameFolderArg = args.Where(a => a.StartsWith("game=", StringComparison.OrdinalIgnoreCase))
                            .Select(a => a.Substring(5).Trim('"')).FirstOrDefault();
        CodeXFolder = args.Where(a => a.StartsWith("codex=", StringComparison.OrdinalIgnoreCase))
                          .Select(a => a.Substring(6).Trim('"')).FirstOrDefault();
        if (plain.Length < 2 || string.IsNullOrEmpty(CodeXFolder))
        {
            Console.WriteLine("usage: sz_rdr_textures index <out.tsv> codex=<dir>");
            Console.WriteLine("       sz_rdr_textures fetch <cache dir> <list file> codex=<dir>");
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
        var fm = OpenGame();
        if (fm == null) return 2;
        return args[0].ToLowerInvariant() == "serve" ? Serve(fm, cwd) : Dispatch(fm, args, cwd);
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    static int Serve(Rpf8FileManager fm, string cwd)
    {
        var input = new StreamReader(Console.OpenStandardInput(), new System.Text.UTF8Encoding(false));
        Console.WriteLine("@@READY");
        string line;
        while ((line = input.ReadLine()) != null)
        {
            var args = line.TrimStart('\uFEFF').Split('\t');
            if (args[0] == "quit") break;
            int code;
            try { code = Dispatch(fm, args, cwd); }
            catch (Exception ex)
            {
                code = 2;
                Console.WriteLine("ERROR " + ex.GetType().Name + ": " + ex.Message);
            }
            Console.WriteLine("@@END " + code);
        }
        return 0;
    }

    static int Dispatch(Rpf8FileManager fm, string[] args, string cwd)
    {
        if (args.Length < 2) { Console.WriteLine("ERROR unknown command"); return 1; }
        var mode = args[0].ToLowerInvariant();
        if (mode == "index") return Index(fm, Abs(args[1], cwd));
        if (mode == "scan" && args.Length >= 3) return Index(fm, Abs(args[2], cwd), new System.Text.RegularExpressions.Regex(args[1], System.Text.RegularExpressions.RegexOptions.IgnoreCase));
        if (mode == "fetch" && args.Length >= 3) return Fetch(fm, Abs(args[1], cwd), Abs(args[2], cwd));
        if (mode == "files" && args.Length >= 3) return ExportFiles(fm, Abs(args[1], cwd), Abs(args[2], cwd));
        Console.WriteLine("ERROR unknown command");
        return 1;
    }

    static bool IsClothingTextureArchive(string path)
    {
        var p = path.ToLowerInvariant();
        return p.EndsWith(".ytd") && (p.Contains("metaped_textures") || p.Contains("component_textures"));
    }

    static int Index(Rpf8FileManager fm, string outPath, System.Text.RegularExpressions.Regex pathFilter = null)
    {
        var files = AllFiles(fm).Where(f => pathFilter == null
            ? IsClothingTextureArchive(f.Path)
            : f.Path.EndsWith(".ytd", StringComparison.OrdinalIgnoreCase) && pathFilter.IsMatch(f.Path)).ToList();
        Console.WriteLine("indexing " + files.Count + " texture dictionaries");
        int done = 0, failed = 0;
        using var w = new StreamWriter(outPath);
        foreach (var f in files.OrderBy(f => f.Path))
        {
            try
            {
                var data = f.Archive.ExtractFile(f, false);
                var pack = data != null ? fm.LoadTexturePack(f, data) : null;
                var names = pack?.Textures?.Keys ?? Enumerable.Empty<string>();
                w.WriteLine(f.Path + "\t" + string.Join(",", names));
            }
            catch (Exception ex)
            {
                failed++;
                Console.WriteLine("FAIL " + f.Path + " " + ex.Message);
            }
            if ((++done % 1000) == 0) Console.WriteLine("  " + done + " / " + files.Count);
        }
        Console.WriteLine("indexed " + (done - failed) + ", failed " + failed);
        return 0;
    }

    static int Fetch(Rpf8FileManager fm, string cacheDir, string listFile)
    {
        // path -> textures to keep (null = all of them)
        var only = new Dictionary<string, HashSet<string>>(StringComparer.OrdinalIgnoreCase);
        foreach (var raw in File.ReadAllLines(listFile))
        {
            var line = raw.Trim();
            if (line.Length == 0) continue;
            var parts = line.Split('	');
            var names = parts.Length > 1
                ? new HashSet<string>(parts[1].Split(',').Select(n => n.Trim()).Where(n => n.Length > 0), StringComparer.OrdinalIgnoreCase)
                : null;
            if (only.TryGetValue(parts[0], out var existing))
            {
                if (existing == null || names == null) only[parts[0]] = null;
                else existing.UnionWith(names);
            }
            else only[parts[0]] = names;
        }
        var wanted = new HashSet<string>(only.Keys, StringComparer.OrdinalIgnoreCase);
        Directory.CreateDirectory(cacheDir);
        var temp = Path.Combine(Path.GetTempPath(), "sz_rdr_textures_" + Environment.ProcessId);
        Directory.CreateDirectory(temp);
        try
        {
            var found = Find(fm, wanted).ToList();
            foreach (var missing in wanted.Except(found.Select(f => f.Path), StringComparer.OrdinalIgnoreCase))
                Console.WriteLine("FAIL " + missing + " not in the game archives");
            // Standard dictionaries first, "+hi" last: where both have a texture, the high
            // resolution one is what stays in the cache.
            foreach (var f in found.OrderBy(f => f.Path.EndsWith("+hi.ytd", StringComparison.OrdinalIgnoreCase)).ThenBy(f => f.Path))
            {
                try
                {
                    var data = f.Archive.ExtractFile(f, false);
                    if (data == null || data.Length == 0) { Console.WriteLine("FAIL " + f.Path + " empty"); continue; }
                    var outDir = Path.Combine(temp, Guid.NewGuid().ToString("N"));
                    Directory.CreateDirectory(outDir);
                    // ConvertToXml writes the dictionary's textures as .dds files under outDir.
                    fm.ConvertToXml(f, data, out _, out _, outDir);
                    int n = 0;
                    only.TryGetValue(f.Path, out var keep);
                    foreach (var dds in Directory.EnumerateFiles(outDir, "*.dds", SearchOption.AllDirectories))
                    {
                        if (keep != null && !keep.Contains(Path.GetFileNameWithoutExtension(dds))) continue;
                        var dest = Path.Combine(cacheDir, Path.GetFileName(dds));
                        File.Copy(dds, dest, true);
                        Console.WriteLine("OK " + Path.GetFileNameWithoutExtension(dds) +
                                          (f.Path.EndsWith("+hi.ytd", StringComparison.OrdinalIgnoreCase) ? " hi" : ""));
                        n++;
                    }
                    if (n == 0) Console.WriteLine("FAIL " + f.Path + " no textures written");
                }
                catch (Exception ex)
                {
                    Console.WriteLine("FAIL " + f.Path + " " + ex.Message);
                }
            }
        }
        finally
        {
            try { Directory.Delete(temp, true); } catch { }
        }
        return 0;
    }

    static int ExportFiles(Rpf8FileManager fm, string outDir, string listFile)
    {
        var lines = File.ReadAllLines(listFile).Select(l => l.Trim()).Where(l => l.Length > 0).ToList();
        var key = new Dictionary<string, int>(StringComparer.OrdinalIgnoreCase);
        for (int i = 0; i < lines.Count; i++) if (!key.ContainsKey(lines[i])) key[lines[i]] = i;
        var found = Find(fm, key.Keys).GroupBy(f => f.Path, StringComparer.OrdinalIgnoreCase)
                                .Select(g => g.First()).ToList();
        foreach (var missing in key.Keys.Except(found.Select(f => f.Path), StringComparer.OrdinalIgnoreCase))
            Console.WriteLine("FAIL " + missing + "\tnot in the game archives");
        foreach (var f in found)
        {
            try
            {
                var data = f.Archive.ExtractFile(f, false);
                if (data == null || data.Length == 0) { Console.WriteLine("FAIL " + f.Path + "\tempty"); continue; }
                var dir = Path.Combine(outDir, key[f.Path].ToString());
                Directory.CreateDirectory(dir);
                string name = f.Name;
                object info = null;
                var xml = fm.ConvertToXml(f, data, out name, out info, dir);
                if (string.IsNullOrEmpty(xml)) { Console.WriteLine("FAIL " + f.Path + "\tno XML converter"); continue; }
                var dest = Path.Combine(dir, Path.GetFileName(name));
                File.WriteAllText(dest, xml);
                Console.WriteLine("OK " + f.Path + "\t" + dest);
            }
            catch (Exception ex)
            {
                Console.WriteLine("FAIL " + f.Path + "\t" + ex.Message);
            }
        }
        return 0;
    }

    // ---- CodeX plumbing (same approach as rpfexport) -----------------------------------

    static Rpf8FileManager OpenGame()
    {
        var game = new RDR2Game();
        var loaded = !string.IsNullOrEmpty(GameFolderArg) && Directory.Exists(GameFolderArg)
            ? GameFolderArg : GameFolderFromCodeXSettings();
        if (!string.IsNullOrEmpty(loaded))
        {
            var fld = typeof(RDR2Game).GetField("GameFolderSetting",
                BindingFlags.Public | BindingFlags.Instance | BindingFlags.Static);
            var setting = fld?.GetValue(fld.IsStatic ? null : game) as Setting;
            if (setting != null) setting.Set(loaded);
        }
        var folder = game.GameFolder;
        if (string.IsNullOrEmpty(folder) || !Directory.Exists(folder))
        {
            Console.WriteLine("ERROR no RDR2 game folder found - set RDR2 Game Folder in the Sollumz import settings");
            return null;
        }
        var fm = game.GetFileManager(true) as Rpf8FileManager;
        if (fm == null) Console.WriteLine("ERROR CodeX could not open the game archives");
        return fm;
    }

    static string GameFolderFromCodeXSettings()
    {
        try
        {
            var ini = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
                                   "CodeX", "CodeX.Settings.ini");
            foreach (var line in File.ReadAllLines(ini))
                if (line.StartsWith("RDR2.GameFolder ", StringComparison.OrdinalIgnoreCase))
                    return line.Substring("RDR2.GameFolder ".Length).Trim();
        }
        catch (Exception) { }
        return null;
    }

    static ILookup<string, GameArchiveFileInfo> ByPath;    // built once: listing every archive takes seconds

    static IEnumerable<GameArchiveFileInfo> Find(Rpf8FileManager fm, IEnumerable<string> paths)
    {
        ByPath ??= AllFiles(fm).ToLookup(f => f.Path, StringComparer.OrdinalIgnoreCase);
        return paths.SelectMany(p => ByPath[p]);
    }

    static IEnumerable<GameArchiveFileInfo> AllFiles(Rpf8FileManager fm)
    {
        foreach (var archive in Archives(fm))
        {
            var all = archive.AllEntries;
            if (all == null) continue;
            foreach (var e in all)
                if (e is GameArchiveFileInfo fi && !string.IsNullOrEmpty(fi.Name))
                    yield return fi;
        }
    }

    // Every archive: the data file manager's collections and the file manager's own fields
    // (top-level archives such as common_0.rpf are only reachable from the latter), plus
    // all nested archives.
    static IEnumerable<GameArchive> Archives(Rpf8FileManager fm)
    {
        var seen = new HashSet<GameArchive>();
        var roots = new List<object>();
        if (fm.DataFileMgr != null)
            foreach (var fld in fm.DataFileMgr.GetType().GetFields(BindingFlags.Public | BindingFlags.Instance))
                roots.Add(fld.GetValue(fm.DataFileMgr));
        for (var t = fm.GetType(); t != null; t = t.BaseType)
            foreach (var fld in t.GetFields(BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Instance | BindingFlags.DeclaredOnly))
            {
                object val;
                try { val = fld.GetValue(fm); } catch { continue; }
                roots.Add(val);
            }
        foreach (var r in roots)
            foreach (var a in Flatten(r))
                if (seen.Add(a)) yield return a;
        foreach (var a in seen.ToList())
            foreach (var c in Descend(a, seen))
                yield return c;
    }

    static IEnumerable<GameArchive> Flatten(object val)
    {
        if (val is GameArchive ga) { yield return ga; yield break; }
        if (val is IDictionary dict)
        {
            foreach (var v in dict.Values)
                foreach (var a in Flatten(v)) yield return a;
            yield break;
        }
        if (val is IEnumerable en && !(val is string))
            foreach (var v in en)
                foreach (var a in Flatten(v)) yield return a;
    }

    static IEnumerable<GameArchive> Descend(GameArchive a, HashSet<GameArchive> seen)
    {
        var kids = a.Children;
        if (kids == null) yield break;
        foreach (var k in kids)
        {
            if (!(k is GameArchive c) || !seen.Add(c)) continue;
            yield return c;
            foreach (var g in Descend(c, seen)) yield return g;
        }
    }
}
