// Game-ready .ycd from a Sollumz/CodeX clip dictionary XML.
//
//   sz_rdr_ycd ycd <in.ycd.xml> <out.ycd> [raw] codex=<dir>
//
// Builds the binary through CodeX's own classes, with three corrections over CodeX's
// "Import XML", which writes files the game cannot use:
//
//  1. Clip lookup table. The game finds a clip in bucket
//     ((joaat(dictionary) << 32) | joaat(clip)) % bucketCount - a 64-bit key, checked on
//     every clip of 452 game dictionaries (9,260 of 9,260). CodeX files clips under
//     (dict + clip) % count, so the game looks in the wrong bucket for ~98% of them.
//  2. Animation channels. CodeX's XML holds only the per-frame values of a channel, so it
//     cannot rebuild the game's compressed channels: a QuantizeFloat comes back without its
//     scale and offset (every value collapses) and an IncrementalFloat has no writer at all
//     (the sequence is corrupt). Every animated float channel is therefore rewritten here
//     from its values: as a QuantizeFloat with a computed scale and offset (default, the
//     game's own format, error below 1e-5) or, with "raw", as an uncompressed RawFloat.
//     Constant channels become StaticFloat. Cached quaternions and static channels are kept.
//  3. Animation names. CodeX writes an empty name string inside each animation (its
//     writer never copies Name into NameRef, unlike its other classes); game files carry
//     "pack:/<name>.anim" there. It is filled in.
//  Nothing else is changed: clips, properties and tags are written by CodeX. Every other
//  header field was compared with a known-working custom dictionary and matches.
//
// Prints "OK <out> <bytes> clips=<n> moved=<n> channels=<n>" or "ERROR ...".
using System;
using System.Collections.Generic;
using System.IO;
using CodeX.Games.RDR2.RSC8;

static class YcdBuild
{
    const double Precision = 1e-5;   // largest rounding error of a quantized value
    const int MaxBits = 24;

    public static int Run(string src, string dst, bool raw)
    {
        var xml = File.ReadAllText(src);
        var pack = CodeX.Core.Utilities.XmlMetaNodeReader.GetMetaNode<CodeX.Games.RDR2.Files.YcdFile>(
            xml, null, Path.GetDirectoryName(Path.GetFullPath(src)));
        var cd = pack?.Clips;
        if (cd == null)
        {
            Console.WriteLine("ERROR the XML is not a clip dictionary");
            return 2;
        }
        int channels = RewriteChannels(cd, raw);
        foreach (var anim in Animations(cd))
        {
            if (string.IsNullOrEmpty(anim.NameRef.Value) && !string.IsNullOrEmpty(anim.Name))
                anim.NameRef = new Rsc8Str(anim.Name);
        }
        int clips, moved;
        FixClipTable(cd, out clips, out moved);
        var data = pack.Save();
        if (data == null || data.Length == 0)
        {
            Console.WriteLine("ERROR CodeX wrote no data");
            return 2;
        }
        File.WriteAllBytes(dst, data);
        Console.WriteLine($"OK {dst} {data.Length} clips={clips} moved={moved} channels={channels}");
        return 0;
    }

    static IEnumerable<Rsc8Anim> Animations(Rsc8ClipDictionary cd)
    {
        var seen = new HashSet<Rsc8Anim>();
        if (cd.AnimDicts.Items != null)
            foreach (var ad in cd.AnimDicts.Items)
                if (ad != null)
                    foreach (var a in ad.Animations)
                        if (a != null && seen.Add(a)) yield return a;
        var extra = cd.AnimDict2.Item;
        if (extra != null)
            foreach (var a in extra.Animations)
                if (a != null && seen.Add(a)) yield return a;
    }

    static int RewriteChannels(Rsc8ClipDictionary cd, bool raw)
    {
        int count = 0;
        foreach (var anim in Animations(cd))
        {
            if (anim.Sequences.Items == null) continue;
            foreach (var seq in anim.Sequences.Items)
            {
                if (seq?.Tracks == null) continue;
                int frames = seq.FrameCount;
                foreach (var track in seq.Tracks)
                {
                    if (track?.Channels == null) continue;
                    for (int c = 0; c < track.Channels.Length; c++)
                    {
                        var ch = track.Channels[c];
                        if (!IsVaryingFloat(ch)) continue;
                        var values = Evaluate(ch, frames);
                        track.Channels[c] = Encode(values, raw);
                        count++;
                    }
                }
                seq.AssociateTrackChannels();
            }
        }
        return count;
    }

    static bool IsVaryingFloat(Rsc8AnimChannel ch) => ch != null && (
        ch.Type == Rsc8AnimChannelType.RawFloat || ch.Type == Rsc8AnimChannelType.QuantizeFloat ||
        ch.Type == Rsc8AnimChannelType.IndirectQuantizeFloat || ch.Type == Rsc8AnimChannelType.LinearFloat ||
        ch.Type == Rsc8AnimChannelType.IncrementalFloat);

    static float[] Evaluate(Rsc8AnimChannel ch, int frames)
    {
        var v = new float[Math.Max(frames, 1)];
        float[] list = ch switch
        {
            Rsc8AnimChannelRawFloat r => r.Values,
            Rsc8AnimChannelQuantizeFloat q => q.Values,
            Rsc8AnimChannelIncrementalFloat i => i.Values,
            Rsc8AnimChannelLinearFloat l => l.Values,
            _ => null,
        };
        for (int f = 0; f < v.Length; f++)
        {
            if (list != null && list.Length > 0) v[f] = list[f % list.Length];
            else
            {
                try { v[f] = ch.EvaluateFloat(f); } catch (Exception) { v[f] = 0; }
            }
        }
        return v;
    }

    static Rsc8AnimChannel Encode(float[] values, bool raw)
    {
        float min = float.PositiveInfinity, max = float.NegativeInfinity;
        foreach (var x in values)
        {
            float y = float.IsFinite(x) ? x : 0;
            if (y < min) min = y;
            if (y > max) max = y;
        }
        if (!(max - min > 1e-7f))
            return new Rsc8AnimChannelStaticFloat { Value = min };
        if (raw)
            return new Rsc8AnimChannelRawFloat { Values = values };
        double range = (double)max - min;
        int bits = (int)Math.Ceiling(Math.Log2(range / (2 * Precision) + 1));
        bits = Math.Clamp(bits, 1, MaxBits);
        float quantum = (float)(range / ((1u << bits) - 1));
        var q = new Rsc8AnimChannelQuantizeFloat { Quantum = quantum, Offset = min, Values = new float[values.Length] };
        for (int f = 0; f < values.Length; f++)
        {
            float y = float.IsFinite(values[f]) ? values[f] : 0;
            uint k = (uint)Math.Clamp(Math.Round((y - min) / quantum), 0, (1u << bits) - 1);
            q.Values[f] = k * quantum + min;      // exactly representable, so CodeX writes k back
        }
        return q;
    }

    static void FixClipTable(Rsc8ClipDictionary cd, out int clips, out int moved)
    {
        var old = cd.Entries.Items ?? Array.Empty<Rsc8ClipDictionaryEntry>();
        var all = new List<Rsc8ClipDictionaryEntry>();
        var where = new Dictionary<Rsc8ClipDictionaryEntry, int>();
        for (int b = 0; b < old.Length; b++)
            for (var e = old[b]; e != null && all.Count < 1000000; e = e.Next.Item)
            {
                all.Add(e);
                where[e] = b;
            }
        clips = all.Count;
        moved = 0;
        int n = Math.Max(old.Length, 1);
        foreach (var e in all) e.MapNext = null;
        var buckets = new Rsc8ClipDictionaryEntry[n];
        foreach (var e in all)
        {
            int b = (int)((((ulong)(uint)e.DictHash << 32) | (uint)e.ClipHash) % (ulong)n);
            if (where[e] != b) moved++;
            if (buckets[b] == null) buckets[b] = e;
            else
            {
                var last = buckets[b];
                while (last.MapNext != null) last = last.MapNext;
                last.MapNext = e;
            }
        }
        cd.Entries = new Rsc8PtrArr<Rsc8ClipDictionaryEntry>(buckets) { Capacity = 0 };
    }
}
