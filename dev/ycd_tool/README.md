# ycdconv (dev tool, not shipped)

Built on the installed CodeX DLLs (F:\Program Files\CodeX29). `dotnet build -c Release -o bin`.
Use absolute paths: the tool changes its working folder to CodeX's.

- `tobin <xml> <ycd> [...]`: XML to .ycd the way CodeX's Import XML does.
- `tobinfixed <xml> <ycd>`: the same, with the clip table written the way the game's own files have it (bucket = ((DictHash << 32) | ClipHash) % buckets).
- `buckets <folder>`: reads the clip and anim tables of every .ycd in a folder into `entries.tsv` (bucket, bucket count, clip hash, dictionary hash). Its printed right/wrong counts use CodeX's key; check `entries.tsv` against the game key ((DictHash << 32) | ClipHash) % count.
- `inspect <ycd>`: prints a .ycd's clip table.
- `toxml <ycd> <xml>`: reads a .ycd back to XML (used to verify built files). Files CodeX itself built from game XML can hang it: those have corrupt compressed channels.
- `fields <ycd>`: prints every header field of the clip dictionary, its animations, sequences and clips (to compare a built file with a working one).
- `incdump <folder> <out.jsonl> <max files>`: writes the raw bit streams of every IncrementalFloat channel, with CodeX's decoded values, for decoder research.

The add-on's own .ycd builder is `dev/rdr_ycd_helper` (shipped as rdr_data/ycd_helper).

See `RDR2 Animation (YCD) Notes.md` in the project folder.
