"""patorch.fasta: records read from plain and gzip FASTA, their codes,
a record longer than the reader's first buffer, and RefSeq genera."""

from std.fs import exists as file_exists, write_file
from patorch.fasta import open_fasta, genus_of, unknown_share, Record

def __path(name: str) -> str:
    """A data file's path, from tests/ or from the repository.

    name: the file in tests/data.
    returns: a path that exists.
    """
    if file_exists("data/" + name):
        return "data/" + name
    return "tests/data/" + name

def codes_text(r: Record) -> str:
    """A record's codes as digits.

    r: the record.
    returns: "0123...".
    """
    var s = ""
    for i in range(len(r.codes)):
        s += str(int(r.codes[i]))
    return s

def test_records() throws IoError:
    """The three records of tests/data/small.fa, plain and gzip: headers,
    codes (lower case, N, IUPAC codes, U), an empty record, text before
    the first header skipped.

    throws IoError: missing data.
    """
    for name in ["small.fa", "small.fa.gz"]:
        var heads: list[str] = []
        var seqs: list[str] = []
        var f = open_fasta(__path(name))
        for rec in f:
            heads.append(rec.header)
            seqs.append(codes_text(rec))
        assert heads.len() == 3, name + ": " + str(heads.len()) + " records"
        assert heads[0] == "NC_1.1 Escherichia coli chromosome", heads[0]
        assert seqs[0] == "012301234", seqs[0]
        assert seqs[1] == "44333", seqs[1]
        assert seqs[2] == "", seqs[2]
        assert genus_of(heads[0]) == "Escherichia"
        assert genus_of(heads[1]) == "Pelagibacter"
        assert genus_of(heads[2]) == "Clostridium"

def test_long_record() throws IoError:
    """A record of 200,000 nucleotides in lines of 70 (the reader's buffer
    grows), then a short one.

    throws IoError: the temporary file.
    """
    var path = "/tmp/patorch_test_long.fa"
    var lines: list[str] = [">long one"]
    var unit = "ACGTTGCA"
    var n = 0
    while n < 200000:
        var line = ""
        for k in range(70 / 8 + 1):
            line += unit
        line = line[0:min(70, 200000 - n)]
        lines.append(line)
        n += line.len()
    lines.append(">short two")
    lines.append("GG")
    write_file(path, "\n".join(lines) + "\n")?
    var f = open_fasta(path)
    var recs: list[Record] = []
    for rec in f:
        recs.append(rec)
    assert recs.len() == 2
    assert len(recs[0].codes) == 200000, str(len(recs[0].codes))
    var unit_codes = [0, 1, 2, 3, 3, 2, 1, 0]
    assert int(recs[0].codes[199999]) == unit_codes[199999 % 70 % 8]
    assert codes_text(recs[1]) == "22"
    assert unknown_share(recs[0].codes, 0, 1000) == 0.0
