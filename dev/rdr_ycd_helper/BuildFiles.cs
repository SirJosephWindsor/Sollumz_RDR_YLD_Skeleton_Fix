// Game files from exported XML (.ydd, .ydr, .yft, .yld, .ybn), through CodeX's own "Import XML".
//
//   sz_rdr_ycd build <list file> codex=<dir>
//
// <list file>: one "<in.xml><TAB><out>" per line. Textures the XML carries are read from the folder
// Sollumz writes them to (named like the file), or else from beside the XML. Each line is answered with
// "OK <out> <bytes>" or "FAIL <out><TAB><why>"; a file is only written when it was built.
using System;
using System.IO;
using System.Linq;

static class BuildFiles
{
    public static int Run(string listFile)
    {
        var fm = new CodeX.Games.RDR2.RPF8.Rpf8FileManager(new CodeX.Games.RDR2.RDR2Game());
        foreach (var line in File.ReadAllLines(listFile).Where(l => l.Contains('\t')))
        {
            var parts = line.Split('\t');
            string src = Path.GetFullPath(parts[0]), dst = Path.GetFullPath(parts[1]);
            try
            {
                var data = fm.ConvertFromXml(File.ReadAllText(src), Path.GetFileName(src), Textures(src));
                if (data == null || data.Length == 0) { Console.WriteLine($"FAIL {dst}\tCodeX wrote no data"); continue; }
                File.WriteAllBytes(dst, data);
                Console.WriteLine($"OK {dst} {data.Length}");
            }
            catch (Exception ex)
            {
                Console.WriteLine($"FAIL {dst}\t{ex.GetType().Name}: {ex.Message.Replace('\n', ' ')}");
            }
        }
        return 0;
    }

    // Sollumz writes a model's own textures into a folder named like the file (x.ydr.xml -> x\);
    // CodeX's own export puts them beside the XML.
    static string Textures(string src)
    {
        var folder = Path.GetDirectoryName(src);
        var name = Path.GetFileNameWithoutExtension(Path.GetFileNameWithoutExtension(src));
        var own = Path.Combine(folder, name);
        return Directory.Exists(own) && Directory.EnumerateFiles(own, "*.dds").Any() ? own : folder;
    }
}
