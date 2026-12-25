// Sollumz RDR helper: clip dictionaries straight from the game's archives.
//
//   sz_rdr_ycd grab <out dir> <list file> codex=<dir> game=<dir>
//
// <list file> holds one archive path per line, without the plain folders inside archives
// (anim_0.rpf/clip_ai_gestures.rpf/name.ycd). Each is written as <out>/<line number>/name.ycd.xml
// with the IncrementalFloat channels decoded (YcdRead.cs). Prints "OK path<tab>xml" or
// "FAIL path<tab>why". Only reads the game.
using System;
using System.Collections;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Reflection;
using CodeX.Core.Engine;
using CodeX.Games.RDR2;
using CodeX.Games.RDR2.RPF8;
using Console = System.Console;

static class Grab
{
    public static int Run(string gameFolder, string outDir, string listFile)
    {
        var wanted = new Dictionary<string, (string line, int index)>(StringComparer.OrdinalIgnoreCase);
        var lines = File.ReadAllLines(listFile).Select(l => l.Trim()).Where(l => l.Length > 0).ToList();
        for (int i = 0; i < lines.Count; i++) wanted[Key(lines[i])] = (lines[i], i);

        var game = new RDR2Game();
        if (!string.IsNullOrEmpty(gameFolder) && Directory.Exists(gameFolder))
        {
            var fld = typeof(RDR2Game).GetField("GameFolderSetting",
                BindingFlags.Public | BindingFlags.Instance | BindingFlags.Static);
            (fld?.GetValue(fld.IsStatic ? null : game) as Setting)?.Set(gameFolder);
        }
        if (string.IsNullOrEmpty(game.GameFolder) || !Directory.Exists(game.GameFolder))
        {
            Console.WriteLine("ERROR no RDR2 game folder found - set RDR2 Game Folder in the Sollumz import settings");
            return 2;
        }
        var fm = game.GetFileManager(true) as Rpf8FileManager;
        if (fm == null)
        {
            Console.WriteLine("ERROR CodeX could not open the game archives");
            return 2;
        }

        var names = wanted.Keys.Select(k => k.Substring(k.LastIndexOf('/') + 1)).ToHashSet(StringComparer.OrdinalIgnoreCase);
        var done = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        foreach (var archive in Archives(fm))
        {
            var all = archive.AllEntries;
            if (all == null) continue;
            foreach (var e in all)
            {
                if (!(e is GameArchiveFileInfo f) || string.IsNullOrEmpty(f.Name) || !names.Contains(f.Name)) continue;
                var key = Key(f.Path);
                if (!wanted.TryGetValue(key, out var w) || !done.Add(key)) continue;
                try
                {
                    var data = f.Archive.ExtractFile(f, false);
                    var dir = Path.Combine(outDir, w.index.ToString());
                    Directory.CreateDirectory(dir);
                    var dst = Path.Combine(dir, f.Name + ".xml");
                    var error = YcdRead.Write(fm.LoadFilePack<CodeX.Games.RDR2.Files.YcdFile>(f, data), dst, out _);
                    Console.WriteLine(error == null ? "OK " + w.line + "\t" + dst : "FAIL " + w.line + "\t" + error);
                }
                catch (Exception ex)
                {
                    Console.WriteLine("FAIL " + w.line + "\t" + ex.Message);
                }
            }
        }
        foreach (var missing in wanted.Where(k => !done.Contains(k.Key)))
            Console.WriteLine("FAIL " + missing.Value.line + "\tnot in the game archives");
        return 0;
    }

    // The path with only the archives and the file name after the first archive, "/" between.
    static string Key(string path)
    {
        var parts = path.Replace('\\', '/').Split('/');
        int first = Array.FindIndex(parts, p => p.EndsWith(".rpf", StringComparison.OrdinalIgnoreCase));
        if (first < 0) return string.Join("/", parts);
        return string.Join("/", parts.Take(first + 1)
            .Concat(parts.Skip(first + 1).Take(Math.Max(0, parts.Length - first - 2))
                         .Where(p => p.EndsWith(".rpf", StringComparison.OrdinalIgnoreCase)))
            .Concat(parts.Skip(Math.Max(first + 1, parts.Length - 1))));
    }

    // Every archive: the data file manager's collections and the file manager's own fields,
    // plus all nested archives (as the texture helper does).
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
