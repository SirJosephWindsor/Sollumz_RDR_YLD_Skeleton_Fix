// Game .ycd -> XML with the game's IncrementalFloat and IndirectQuantizeFloat channels right.
//
//   sz_rdr_ycd toxml <in.ycd> <out.ycd.xml> codex=<dir>
//
// CodeX reads the file and writes the XML, except for IncrementalFloat channels (45% of all
// game channels): CodeX's reader assumes the wrong chunk size and step coding and returns
// impossible values for a third of the game's rotations. They are decoded here instead.
//
// IndirectQuantizeFloat is a list of values and one index into it per frame. CodeX reads both
// but writes only the list, which then reads as one value per frame, over and over. The values
// are written out frame by frame here, so the XML carries the timing.
//
// IncrementalFloat layout (worked out from the game's files, 2026-11-27):
//   header   int32 NumInts (channel size in 32-bit words, header included), int32 Counts,
//            float Quantum, float Offset.   Counts: byte0 = c1, byte1 = c2, byte2 = c3.
//   then a bit stream, least significant bit first, starting right after the header:
//     chunk offsets   nc x c1 bits   nc = ceil(frames / 64): one chunk per 64 frames
//     chunk starts    nc x c2 bits   the chunk's first value, in quanta
//     widths          per chunk, one unary code (k zeros, then a one) per group of 4 steps
//                     (ceil((chunk frames - 1) / 4) groups): the bit width k of those 4 steps
//   padded to a 32-bit word, then 4 lanes of c3 words each, their words interleaved
//   (word w of lane j is word 4w + j). Lane j holds step 4g + j of every group g, k bits
//   each; chunk c's steps start at bit offsets[c] of every lane.
//   A step is a zigzag-coded change of velocity: velocity starts at 0 in every chunk,
//   velocity += step, value += velocity. Frame value = value * Quantum + Offset.
// Checked on the game's files: across 17,022 chunk boundaries the decoded chunk runs into
// the next chunk's stored start (median 1 quantum), and none of 16,000 channels decodes to an
// impossible value (CodeX: 4,680 of 14,165 rotation channels).
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Reflection;
using CodeX.Games.RDR2.RSC8;

static class YcdRead
{
    public static int Run(string src, string dst)
    {
        var data = File.ReadAllBytes(src);
        var name = Path.GetFileName(src);
        var fm = new CodeX.Games.RDR2.RPF8.Rpf8FileManager(new CodeX.Games.RDR2.RDR2Game());
        var entry = fm.CreateFileEntry(name, name, ref data);
        var error = Write(fm.LoadFilePack<CodeX.Games.RDR2.Files.YcdFile>(entry, data), dst, out var fixedChannels);
        if (error != null)
        {
            Console.WriteLine("ERROR " + error + ": " + src);
            return 2;
        }
        Console.WriteLine($"OK {dst} incremental={fixedChannels}");
        return 0;
    }

    // Decode the IncrementalFloat channels and write the XML. Returns what went wrong, or null.
    public static string Write(CodeX.Games.RDR2.Files.YcdFile pack, string dst, out int fixedChannels)
    {
        fixedChannels = 0;
        if (pack?.Clips == null) return "not a clip dictionary";
        var numIntsField = typeof(Rsc8AnimChannelIncrementalFloat).GetField("NumInts", BindingFlags.NonPublic | BindingFlags.Instance);
        var expanded = new HashSet<Rsc8AnimChannelIndirectQuantizeFloat>();
        foreach (var ad in pack.Clips.AnimDicts.Items ?? Array.Empty<Rsc8AnimDictionary>())
        {
            if (ad == null) continue;
            foreach (var anim in ad.Animations)
            {
                if (anim?.Sequences.Items == null) continue;
                foreach (var seq in anim.Sequences.Items)
                {
                    if (seq?.Tracks == null || seq.Data == null) continue;
                    foreach (var track in seq.Tracks)
                    {
                        if (track?.Channels == null) continue;
                        foreach (var ch in track.Channels)
                        {
                            if (ch is Rsc8AnimChannelIndirectQuantizeFloat ind)
                            {
                                var list = ind.Values;
                                if (list is { Length: > 0 } && ind.Frames != null && expanded.Add(ind))
                                    ind.Values = ind.Frames.Select(f => list[(int)(f % (uint)list.Length)]).ToArray();
                                continue;
                            }
                            if (ch is not Rsc8AnimChannelIncrementalFloat inc) continue;
                            var values = Decode(seq.Data, inc.DataOffset * 4, seq.FrameCount);
                            if (values == null) continue;
                            inc.Values = values;
                            fixedChannels++;
                        }
                    }
                }
            }
        }
        var xml = CodeX.Core.Utilities.XmlMetaNodeWriter.GetXml("RDR2ClipDictionary", pack, Path.GetDirectoryName(Path.GetFullPath(dst)));
        if (string.IsNullOrEmpty(xml)) return "CodeX wrote no XML";
        File.WriteAllText(dst, xml);
        return null;
    }

    static bool Bit(byte[] d, long i) => (i >> 3) < d.Length && ((d[i >> 3] >> (int)(i & 7)) & 1) != 0;

    static uint Bits(byte[] d, long pos, int n)
    {
        uint v = 0;
        for (int i = 0; i < n; i++)
            if (Bit(d, pos + i)) v |= 1u << i;
        return v;
    }

    /// <summary>Per-frame values of the IncrementalFloat channel whose header starts at byte <paramref name="start"/>.</summary>
    public static float[] Decode(byte[] d, int start, int frames)
    {
        if (start < 0 || start + 16 > d.Length || frames <= 0) return null;
        int counts = BitConverter.ToInt32(d, start + 4);
        float quantum = BitConverter.ToSingle(d, start + 8);
        float offset = BitConverter.ToSingle(d, start + 12);
        int c1 = counts & 0xFF, c2 = (counts >> 8) & 0xFF, c3 = (counts >> 16) & 0xFF;
        long origin = (long)start * 8;
        long pos = origin + 128;
        long end = (long)d.Length * 8;
        int nc = (frames + 63) / 64;
        var offs = new uint[nc];
        var starts = new uint[nc];
        for (int c = 0; c < nc; c++) { offs[c] = Bits(d, pos, c1); pos += c1; }
        for (int c = 0; c < nc; c++) { starts[c] = Bits(d, pos, c2); pos += c2; }
        var widths = new int[nc][];
        for (int c = 0; c < nc; c++)
        {
            int steps = Math.Min(64, frames - c * 64) - 1;
            var w = new int[(steps + 3) / 4];
            for (int g = 0; g < w.Length; g++)
            {
                int k = 0;
                while (pos < end && !Bit(d, pos) && k < 32) { k++; pos++; }
                pos++;
                w[g] = k;
            }
            widths[c] = w;
        }
        long rel = pos - origin;
        long baseBit = origin + rel + ((32 - rel % 32) % 32);
        var values = new float[frames];
        int f = 0;
        for (int c = 0; c < nc && f < frames; c++)
        {
            int steps = Math.Min(64, frames - c * 64) - 1;
            var lane = new long[4];
            for (int j = 0; j < 4; j++) lane[j] = offs[c];
            long x = starts[c], vel = 0;
            values[f++] = (float)(x * (double)quantum + offset);
            int n = 0;
            foreach (int k in widths[c])
            {
                for (int j = 0; j < 4 && n < steps; j++)
                {
                    uint u = 0;
                    for (int i = 0; i < k; i++)
                    {
                        long t = lane[j] + i;
                        if (Bit(d, baseBit + ((t >> 5) * 4 + j) * 32 + (t & 31))) u |= 1u << i;
                    }
                    lane[j] += k;
                    long step = (long)(u >> 1) ^ -(long)(u & 1);
                    vel += step;
                    x += vel;
                    if (f < frames) values[f++] = (float)(x * (double)quantum + offset);
                    n++;
                }
            }
        }
        return values;
    }
}
