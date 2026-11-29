using System;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using Console = System.Console;

static class Program
{
    const string CodeXFolder = @"F:\Program Files\CodeX29";
    static int Main(string[] args)
    {
        AppDomain.CurrentDomain.AssemblyResolve += (s, e) =>
        {
            var dll = Path.Combine(CodeXFolder, new AssemblyName(e.Name).Name + ".dll");
            return File.Exists(dll) ? Assembly.LoadFrom(dll) : null;
        };
        SetDllDirectory(CodeXFolder);
        return Run(args);
    }
    // XML -> clip dictionary as CodeX imports it, then the clip table rebuilt with the game's bucket key
    static void ToBinFixed(string src, string dst)
    {
        var xml = File.ReadAllText(src);
        var pack = CodeX.Core.Utilities.XmlMetaNodeReader.GetMetaNode<CodeX.Games.RDR2.Files.YcdFile>(xml, null, Path.GetDirectoryName(Path.GetFullPath(src)));
        var cd = pack.Clips;
        var old = cd.Entries.Items;
        var all = new System.Collections.Generic.List<CodeX.Games.RDR2.RSC8.Rsc8ClipDictionaryEntry>();
        int chainSteps = 0;
        foreach (var head in old) for (var e = head; e != null && chainSteps < 100000; e = e.Next.Item, chainSteps++) all.Add(e);
        Console.WriteLine($"read {cd.Name}: {all.Count} clip entries in {old.Length} buckets (chain steps {chainSteps})");
        int n = old.Length, moved = 0;
        var where = new System.Collections.Generic.Dictionary<object, int>();
        for (int b = 0; b < old.Length; b++) for (var e = old[b]; e != null; e = e.Next.Item) where[e] = b;
        foreach (var e in all) e.MapNext = null;
        var buckets = new CodeX.Games.RDR2.RSC8.Rsc8ClipDictionaryEntry[n];
        foreach (var e in all)
        {
            int b = (int)((((ulong)(uint)e.DictHash << 32) | (uint)e.ClipHash) % (ulong)n);
            if (where[e] != b) moved++;
            if (buckets[b] == null) buckets[b] = e;
            else { var last = buckets[b]; while (last.MapNext != null) last = last.MapNext; last.MapNext = e; }
        }
        cd.Entries = new CodeX.Games.RDR2.RSC8.Rsc8PtrArr<CodeX.Games.RDR2.RSC8.Rsc8ClipDictionaryEntry>(buckets) { Capacity = 0 };
        var data = pack.Save();
        File.WriteAllBytes(dst, data);
        Console.WriteLine($"{moved} of {all.Count} clips moved to the game's bucket -> {dst} ({data.Length} bytes)");
    }


    // Every scalar field of the loaded clip dictionary, its anim dictionaries, animations, sequences and clips.
    static void Fields(CodeX.Games.RDR2.RPF8.Rpf8FileManager fm, string src)
    {
        var data = File.ReadAllBytes(src);
        var name = Path.GetFileName(src);
        var fi = fm.CreateFileEntry(name, name, ref data);
        var ycd = fm.LoadFilePack<CodeX.Games.RDR2.Files.YcdFile>(fi, data);
        var seen = new System.Collections.Generic.HashSet<object>(System.Collections.Generic.ReferenceEqualityComparer.Instance);
        Dump("dict", ycd.Clips, 0, seen);
    }
    static object Get(object o, string n) { var t = o.GetType(); var f = t.GetField(n, BindingFlags.Public|BindingFlags.NonPublic|BindingFlags.Instance); if (f != null) return f.GetValue(o); var p = t.GetProperty(n, BindingFlags.Public|BindingFlags.NonPublic|BindingFlags.Instance); return p?.GetValue(o); }
    static bool Scalar(Type t) => t.IsPrimitive || t.IsEnum || t == typeof(string) || t.FullName == "CodeX.Core.Utilities.JenkHash" || t.Name == "Vector4" || t.Name == "Vector3";
    static void Dump(string path, object o, int depth, System.Collections.Generic.HashSet<object> seen)
    {
        if (o == null || depth > 9) return;
        var t = o.GetType();
        if (!t.IsValueType && !seen.Add(o)) return;
        foreach (var f in t.GetFields(BindingFlags.Public | BindingFlags.Instance))
        {
            object v; try { v = f.GetValue(o); } catch { continue; }
            var ft = f.FieldType;
            if (Scalar(ft)) { if (f.Name != "Data" ) Console.WriteLine($"{path}.{f.Name} = {v}"); continue; }
            if (v == null) { Console.WriteLine($"{path}.{f.Name} = null"); continue; }
            if (ft.Name.StartsWith("Rsc8Str")) { Console.WriteLine($"{path}.{f.Name} = \"{ft.GetField("Value")?.GetValue(v) ?? ft.GetProperty("Value")?.GetValue(v)}\""); continue; }
            if (ft.Name.StartsWith("Rsc8Ptr`") || ft.Name.StartsWith("Rsc8PtrPtr")) { var it = Get(v,"Item"); Console.WriteLine($"{path}.{f.Name} -> {(it == null ? "null" : it.GetType().Name)}"); if (it != null && f.Name != "Owner" && f.Name != "BlockMap") Dump(path + "." + f.Name, it, depth + 1, seen); continue; }
            if (ft.Name.StartsWith("Rsc8PtrArr`") || ft.Name.StartsWith("Rsc8Arr`"))
            {
                var items = Get(v,"Items") as Array;
                Console.WriteLine($"{path}.{f.Name} [{items?.Length}] count={Get(v,"Count")} cap={Get(v,"Capacity")}");
                if (items != null) for (int i = 0; i < Math.Min(items.Length, 4); i++) { var it = items.GetValue(i); if (it != null && Scalar(it.GetType())) Console.WriteLine($"{path}.{f.Name}[{i}] = {it}"); else Dump($"{path}.{f.Name}[{i}]", it, depth + 1, seen); }
                continue;
            }
            if (ft.IsArray) { var a = (Array)v; Console.WriteLine($"{path}.{f.Name} array[{a.Length}]"); if (f.Name == "Tracks" || f.Name == "Channels") continue; for (int i = 0; i < Math.Min(a.Length, 3); i++) Dump($"{path}.{f.Name}[{i}]", a.GetValue(i), depth + 1, seen); continue; }
            if (ft.IsValueType) { Console.WriteLine($"{path}.{f.Name} = {v}"); continue; }
            if (ft.Namespace != null && ft.Namespace.StartsWith("CodeX")) Dump(path + "." + f.Name, v, depth + 1, seen);
        }
    }


    // Raw IncrementalFloat channels of every .ycd in a folder, one JSON line each, for decoder research.
    static void IncDump(CodeX.Games.RDR2.RPF8.Rpf8FileManager fm, string folder, string outPath, int maxFiles)
    {
        using var w = new StreamWriter(outPath);
        int files = 0, chans = 0;
        foreach (var src in Directory.GetFiles(folder, "*.ycd", SearchOption.AllDirectories).OrderBy(x => x))
        {
            if (files++ >= maxFiles) break;
            try
            {
                var data = File.ReadAllBytes(src);
                var name = Path.GetFileName(src);
                var fi = fm.CreateFileEntry(name, name, ref data);
                var ycd = fm.LoadFilePack<CodeX.Games.RDR2.Files.YcdFile>(fi, data);
                foreach (var ad in ycd.Clips.AnimDicts.Items ?? Array.Empty<CodeX.Games.RDR2.RSC8.Rsc8AnimDictionary>())
                foreach (var anim in ad.Animations)
                {
                    var seqs = anim.Sequences.Items; if (seqs == null) continue;
                    for (int si = 0; si < seqs.Length; si++)
                    {
                        var seq = seqs[si]; if (seq?.Tracks == null) continue;
                        for (int ti = 0; ti < seq.Tracks.Length; ti++)
                        {
                            var tr = seq.Tracks[ti]; if (tr?.Channels == null) continue;
                            for (int ci = 0; ci < tr.Channels.Length; ci++)
                            {
                                var qch = tr.Channels[ci] as CodeX.Games.RDR2.RSC8.Rsc8AnimChannelQuantizeFloat;
                                if (qch != null && Environment.GetEnvironmentVariable("DUMP_QUANT") == "1")
                                {
                                    var qv = string.Join(",", (qch.Values ?? Array.Empty<float>()).Select(v => v.ToString("R", System.Globalization.CultureInfo.InvariantCulture)));
                                    w.WriteLine("{\"kind\":\"quant\",\"file\":\"" + name + "\",\"anim\":\"" + anim.Name + "\",\"seq\":" + si + ",\"track\":" + ti + ",\"ch\":" + ci +
                                        ",\"bone\":" + tr.BoneId.BoneId + ",\"trackid\":" + tr.BoneId.TrackId + ",\"type\":" + tr.BoneId.TypeId + ",\"frames\":" + seq.FrameCount + ",\"codex\":[" + qv + "]}");
                                    continue;
                                }
                                var sch = tr.Channels[ci] as CodeX.Games.RDR2.RSC8.Rsc8AnimChannelStaticFloat;
                                if (sch != null && Environment.GetEnvironmentVariable("DUMP_QUANT") == "1")
                                {
                                    w.WriteLine("{\"kind\":\"static\",\"file\":\"" + name + "\",\"anim\":\"" + anim.Name + "\",\"seq\":" + si + ",\"track\":" + ti + ",\"ch\":" + ci +
                                        ",\"bone\":" + tr.BoneId.BoneId + ",\"trackid\":" + tr.BoneId.TrackId + ",\"type\":" + tr.BoneId.TypeId + ",\"frames\":" + seq.FrameCount + ",\"codex\":[" + sch.Value.ToString("R", System.Globalization.CultureInfo.InvariantCulture) + "]}");
                                    continue;
                                }
                                var ch = tr.Channels[ci] as CodeX.Games.RDR2.RSC8.Rsc8AnimChannelIncrementalFloat;
                                if (ch == null) continue;
                                var t = ch.GetType();
                                int numInts = (int)t.GetField("NumInts", BindingFlags.NonPublic | BindingFlags.Instance).GetValue(ch);
                                int counts = (int)t.GetField("Counts", BindingFlags.NonPublic | BindingFlags.Instance).GetValue(ch);
                                int start = ch.DataOffset * 4;
                                int len = Math.Min(numInts * 4, seq.Data.Length - start);
                                var bytes = new byte[Math.Max(len, 0)];
                                if (len > 0) Buffer.BlockCopy(seq.Data, start, bytes, 0, len);
                                var vals = string.Join(",", (ch.Values ?? Array.Empty<float>()).Select(v => v.ToString("R", System.Globalization.CultureInfo.InvariantCulture)));
                                w.WriteLine("{\"file\":\"" + name + "\",\"anim\":\"" + anim.Name + "\",\"seq\":" + si + ",\"track\":" + ti + ",\"ch\":" + ci +
                                    ",\"bone\":" + tr.BoneId.BoneId + ",\"trackid\":" + tr.BoneId.TrackId + ",\"type\":" + tr.BoneId.TypeId + ",\"frames\":" + seq.FrameCount + ",\"chunk\":" + seq.ChunkSize +
                                    ",\"numInts\":" + numInts + ",\"counts\":" + counts + ",\"quantum\":" + ch.Quantum.ToString("R", System.Globalization.CultureInfo.InvariantCulture) +
                                    ",\"offset\":" + ch.Offset.ToString("R", System.Globalization.CultureInfo.InvariantCulture) + ",\"bytes\":\"" + Convert.ToBase64String(bytes) + "\",\"codex\":[" + vals + "]}");
                                chans++;
                            }
                        }
                    }
                }
            }
            catch (Exception ex) { Console.WriteLine("FAIL " + src + " " + ex.Message); }
        }
        Console.WriteLine($"files {files} incremental channels {chans}");
    }

    static void Inspect(CodeX.Games.RDR2.RPF8.Rpf8FileManager fm, string src)
    {
        var data = File.ReadAllBytes(src);
        var name = Path.GetFileName(src);
        Console.WriteLine("loading " + data.Length); Console.Out.Flush();
        var fi = fm.CreateFileEntry(name, name, ref data);
        Console.WriteLine("entry, " + data.Length + " bytes"); Console.Out.Flush();
        var ycd = fm.LoadFilePack<CodeX.Games.RDR2.Files.YcdFile>(fi, data);
        Console.WriteLine("loaded"); Console.Out.Flush();
        var cd = ycd.Clips;
        var items = cd.Entries.Items;
        Console.WriteLine($"dict {cd.Name} buckets {items?.Length} count {cd.EntriesCount}");
        for (int b = 0; b < (items?.Length ?? 0); b++)
        {
            int steps = 0; var s = "";
            for (var e = items[b]; e != null && steps < 20; e = e.Next.Item, steps++) s += " " + e.Item.Item?.Name;
            if (s != "") Console.WriteLine($"  [{b}]{s}{(steps >= 20 ? " ... CYCLE?" : "")}");
        }
        var amap = cd.AnimMap.Items;
        for (int b = 0; b < (amap?.Length ?? 0); b++)
        {
            int steps = 0; var s = "";
            for (var e = amap[b]; e != null && steps < 20; e = e.MapNext, steps++) s += " " + e.ToString();
            if (s != "") Console.WriteLine($"  anim[{b}]{s}{(steps >= 20 ? " ... CYCLE?" : "")}");
        }
    }

    static void FixBuckets(CodeX.Games.RDR2.RPF8.Rpf8FileManager fm, string src, string dst)
    {
        var data = File.ReadAllBytes(src);
        var name = Path.GetFileName(dst);
        var fi = fm.CreateFileEntry(name, name, ref data);
        var ycd = fm.LoadFilePack<CodeX.Games.RDR2.Files.YcdFile>(fi, data);
        var cd = ycd.Clips;
        var old = cd.Entries.Items;
        var all = new System.Collections.Generic.List<CodeX.Games.RDR2.RSC8.Rsc8ClipDictionaryEntry>();
        foreach (var head in old) for (var e = head; e != null; e = e.Next.Item) all.Add(e);
        int n = old.Length, moved = 0;
        var buckets = new CodeX.Games.RDR2.RSC8.Rsc8ClipDictionaryEntry[n];
        for (int b = 0; b < old.Length; b++) for (var e = old[b]; e != null; e = e.Next.Item) { }
        var where = new System.Collections.Generic.Dictionary<object, int>();
        for (int b = 0; b < old.Length; b++) for (var e = old[b]; e != null; e = e.Next.Item) where[e] = b;
        foreach (var e in all) e.MapNext = null;
        foreach (var e in all)
        {
            int b = (int)((((ulong)(uint)e.DictHash << 32) | (uint)e.ClipHash) % (ulong)n);
            if (where[e] != b) moved++;
            if (buckets[b] == null) buckets[b] = e;
            else { var last = buckets[b]; while (last.MapNext != null) last = last.MapNext; last.MapNext = e; }
        }
        cd.Entries = new CodeX.Games.RDR2.RSC8.Rsc8PtrArr<CodeX.Games.RDR2.RSC8.Rsc8ClipDictionaryEntry>(buckets) { Capacity = 0 };
        var outData = ycd.Save();
        File.WriteAllBytes(dst, outData);
        Console.WriteLine($"{all.Count} clips, {moved} moved to the game's bucket, {n} buckets -> {dst} ({outData.Length} bytes)");
    }

    static void Buckets(CodeX.Games.RDR2.RPF8.Rpf8FileManager fm, string folder)
    {
        using var dump = new StreamWriter(Path.Combine(folder, "entries.tsv"));
        int rsame = 0, rdiff = 0, files = 0, ok = 0, bad = 0, aok = 0, abad = 0, alt = 0, failed = 0, multi = 0;
        foreach (var path in Directory.GetFiles(folder, "*.ycd", SearchOption.AllDirectories))
        {
            try
            {
                var data = File.ReadAllBytes(path);
                var name = Path.GetFileName(path);
                var fi = fm.CreateFileEntry(name, name, ref data);
                var ycd = fm.LoadFilePack<CodeX.Games.RDR2.Files.YcdFile>(fi, data);
                var cd = ycd.Clips;
                files++;
                var items = cd.Entries.Items;
                if (items != null)
                    for (int b = 0; b < items.Length; b++)
                        for (var e = items[b]; e != null; e = e.Next.Item)
                        {
                            dump.WriteLine($"{name}	{b}	{items.Length}	{(uint)e.ClipHash}	{(uint)e.DictHash}	{e.Item.Item?.Name}	{cd.Name}	{(uint)cd.NameHash}");
                            if ((uint)e.MapKey % (uint)items.Length == b) ok++; else { bad++; if ((uint)e.ClipHash % (uint)items.Length == b) alt++; if (bad < 6) Console.WriteLine("clip bucket mismatch " + name + " " + e); }
                        }
                var amap = cd.AnimMap.Items;
                if (amap != null)
                    for (int b = 0; b < amap.Length; b++)
                        for (var e = amap[b]; e != null; e = e.MapNext)
                        {
                            if ((uint)e.MapKey % (uint)amap.Length == b) aok++; else { abad++; if (abad < 4) Console.WriteLine("anim bucket mismatch " + name + " " + e); }
                        }
                if ((cd.AnimDictImports.Items?.Length ?? 0) > 1) multi++;
                // what the installed CodeX does when it builds the table from a clip list (XML import)
                var before = new System.Collections.Generic.Dictionary<uint, int>();
                if (items != null) for (int b = 0; b < items.Length; b++) for (var e = items[b]; e != null; e = e.Next.Item) before[(uint)e.ClipHash] = b * 100000 + items.Length;
                var clips = cd.Clips;
                cd.Entries = new();
                cd.BuildClips(clips);
                var after = cd.Entries.Items;
                if (after != null) for (int b = 0; b < after.Length; b++) for (var e = after[b]; e != null; e = e.Next.Item)
                { if (before.TryGetValue((uint)e.ClipHash, out var v) && v == b * 100000 + after.Length) rsame++; else rdiff++; }
            }
            catch (Exception ex) { failed++; if (failed < 4) Console.WriteLine("FAIL " + path + ": " + ex.Message); }
        }
        Console.WriteLine($"files {files} failed {failed}; clip entries in the right bucket {ok}, wrong {bad} (of which ClipHash-only fits {alt}); anim entries right {aok}, wrong {abad}; dicts importing several anim dicts {multi}; installed CodeX rebuild: same slot {rsame}, different {rdiff}");
    }

    [DllImport("kernel32", CharSet = CharSet.Unicode, SetLastError = true)]
    static extern bool SetDllDirectory(string path);

    [MethodImpl(MethodImplOptions.NoInlining)]
    static int Run(string[] args)
    {
        Directory.SetCurrentDirectory(CodeXFolder);
        var game = new CodeX.Games.RDR2.RDR2Game();
        string folder = null;
        try {
            var ini = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "CodeX", "CodeX.Settings.ini");
            foreach (var line in File.ReadAllLines(ini))
                if (line.StartsWith("RDR2.GameFolder ", StringComparison.OrdinalIgnoreCase)) folder = line.Substring(16).Trim();
        } catch (Exception) { }
        var fld = typeof(CodeX.Games.RDR2.RDR2Game).GetField("GameFolderSetting", BindingFlags.Public | BindingFlags.Instance | BindingFlags.Static);
        var setting = fld?.GetValue(fld.IsStatic ? null : game) as CodeX.Core.Engine.Setting;
        if (setting != null && folder != null) setting.Set(folder);
        Console.WriteLine("game folder: " + game.GameFolder);
        var fm = game.GetFileManager(true) as CodeX.Games.RDR2.RPF8.Rpf8FileManager;
        Console.WriteLine("archives open");
        if (args[0] == "buckets") { Buckets(fm, args[1]); return 0; }
        if (args[0] == "tobinfixed") { ToBinFixed(args[1], args[2]); return 0; }
        if (args[0] == "inspect") { Inspect(fm, args[1]); return 0; }
        if (args[0] == "fields") { Fields(fm, args[1]); return 0; }
        if (args[0] == "incdump") { IncDump(fm, args[1], args[2], int.Parse(args[3])); return 0; }
        if (args[0] == "fixbuckets") { FixBuckets(fm, args[1], args[2]); return 0; }
        for (int i = 1; i + 1 < args.Length; i += 2)
        {
            string src = args[i], dst = args[i + 1];
            try
            {
                if (args[0] == "tobin")
                {
                    var xml = File.ReadAllText(src);
                    var name = Path.GetFileName(dst);
                    var data = fm.ConvertFromXml(xml, name + ".xml", Path.GetDirectoryName(Path.GetFullPath(src)));
                    if (data == null || data.Length == 0) { Console.WriteLine("FAIL tobin " + src + ": no data"); continue; }
                    File.WriteAllBytes(dst, data);
                    Console.WriteLine("OK tobin " + src + " -> " + dst + " (" + data.Length + " bytes)");
                }
                else
                {
                    var data = File.ReadAllBytes(src);
                    var name = Path.GetFileName(src);
                    Console.WriteLine("read " + data.Length + " bytes; creating entry"); Console.Out.Flush();
                    var orig = (byte[])data.Clone();
                    var fi = fm.CreateFileEntry(name, name, ref data);
                    if (Environment.GetEnvironmentVariable("YCD_ORIG") == "1") data = orig;
                    Console.WriteLine("entry " + (fi == null ? "null" : fi.GetType().Name) + " size " + data.Length + "; converting"); Console.Out.Flush();
                    string newname; object info;
                    var xml = fm.ConvertToXml(fi, data, out newname, out info, Path.GetDirectoryName(Path.GetFullPath(dst)));
                    if (string.IsNullOrEmpty(xml)) { Console.WriteLine("FAIL toxml " + src); continue; }
                    File.WriteAllText(dst, xml);
                    Console.WriteLine("OK toxml " + src + " -> " + dst + " (" + xml.Length + " chars)");
                }
            }
            catch (Exception ex) { Console.WriteLine("FAIL " + args[0] + " " + src + ": " + ex.GetType().Name + " " + ex.Message + " | " + ex.StackTrace); }
        }
        return 0;
    }
}
