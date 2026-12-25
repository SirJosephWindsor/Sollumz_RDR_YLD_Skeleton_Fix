// Loose game files (a mod's .ydd, .ytd, .yld or binary .ymt) to CodeX XML, the same way
// CodeX's own export writes them. Never opens the game.
using System;
using System.IO;
using System.Linq;

static class LooseXml
{
    // <list file>: one file path per line. Each is written into its own folder
    // <out dir>\<line number>\ (textures land beside the XML), and reported as
    // "OK <path>\t<written file>" or "FAIL <path>\t<why>".
    public static int Run(string outDir, string listFile)
    {
        // Shader, bone and drawable names are stored as hashes; CodeX's name list spells them out.
        foreach (var game in new[] { "CodeX.Games.RDR2", "RDR2" })
            CodeX.Core.Utilities.JenkIndex.LoadStringsFile(game);
        var fm = new CodeX.Games.RDR2.RPF8.Rpf8FileManager(new CodeX.Games.RDR2.RDR2Game());
        var lines = File.ReadAllLines(listFile).Select(l => l.Trim()).Where(l => l.Length > 0).ToList();
        for (int i = 0; i < lines.Count; i++)
        {
            try
            {
                var data = File.ReadAllBytes(lines[i]);
                var name = Path.GetFileName(lines[i]).ToLowerInvariant();
                var entry = fm.CreateFileEntry(name, name, ref data);
                var dir = Path.Combine(outDir, i.ToString());
                Directory.CreateDirectory(dir);
                string newName = name;
                object info = null;
                var xml = fm.ConvertToXml(entry, data, out newName, out info, dir);
                if (string.IsNullOrEmpty(xml))
                {
                    Console.WriteLine("FAIL " + lines[i] + "\tno XML converter");
                    continue;
                }
                var dest = Path.Combine(dir, Path.GetFileName(newName));
                File.WriteAllText(dest, xml);
                Console.WriteLine("OK " + lines[i] + "\t" + dest);
            }
            catch (Exception ex)
            {
                Console.WriteLine("FAIL " + lines[i] + "\t" + ex.Message);
            }
        }
        return 0;
    }
}
