// A .ynv from a navmesh XML, through CodeX's own "Import XML".
//
//   sz_rdr_ycd ynv <in.ynv.xml> <out.ynv> codex=<dir>
//
// Unlike clip dictionaries, navmeshes need no corrections: game tiles exported to XML, built with
// this and read back are unchanged.
//
// Prints "OK <out> <bytes>" or "ERROR ...".
using System;
using System.IO;

static class YnvBuild
{
    public static int Run(string src, string dst)
    {
        var pack = CodeX.Core.Utilities.XmlMetaNodeReader.GetMetaNode<CodeX.Games.RDR2.Files.YnvFile>(
            File.ReadAllText(src), null, Path.GetDirectoryName(Path.GetFullPath(src)));
        var data = pack?.Save();
        if (data == null || data.Length == 0)
        {
            Console.WriteLine("ERROR CodeX wrote no data");
            return 2;
        }
        File.WriteAllBytes(dst, data);
        Console.WriteLine($"OK {dst} {data.Length}");
        return 0;
    }
}
