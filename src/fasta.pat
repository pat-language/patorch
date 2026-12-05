"""patorch.fasta: DNA for a network. A FASTA file (gzip, BGZF or plain)
read one record at a time, so a file of any size streams through a
fixed memory: the largest record's. Nucleotides are coded 0 to 4 (A, C,
G, T, anything else: N and the IUPAC ambiguity codes), the indices of an
Embedding.

    var f = open_fasta("phage.fna.gz")?
    for rec in f:
        print(rec.header, len(rec.codes))
"""

from std.gz import gz_open, GzFile

# the code of anything but A, C, G and T
CODE_N = 4

def code_of(b: uint8) -> uint8:
    """A nucleotide's code.

    b: the FASTA byte (either case; U as T).
    returns: 0 A, 1 C, 2 G, 3 T, 4 anything else.
    """
    var c = int(b) | 32
    if c == 97:
        return uint8(0)
    if c == 99:
        return uint8(1)
    if c == 103:
        return uint8(2)
    if c == 116 or c == 117:
        return uint8(3)
    return uint8(CODE_N)

class Record:
    """One FASTA record.

    header: the header line without its '>'.
    codes: the sequence, coded (code_of).
    """
    header: str
    codes: ndarray[uint8, 1]

class FastaReader:
    """A FASTA file read record by record (`for rec in reader`).

    f: the file.
    header: the header of the record to come ("" before the first).
    started: a header has been read.
    done: the file is exhausted.
    buf: the sequence being read (grown by doubling).
    """
    f: GzFile
    header: str = ""
    started: bool = false
    done: bool = false
    buf: ndarray[uint8, 1] = ndarray(1 << 16, uint8(0))

    def next(var self) -> Option[Record]:
        """The next record (its lines joined, coded); None at the end. Text
        before the first header is skipped.

        returns: the record.
        """
        if self.done:
            return None
        var n = 0
        while true:
            var len_ = self.f.skip_line()
            if len_ < 0:
                self.done = true
                break
            if len_ > 0 and self.f.line_byte(0) == uint8(62):
                var h = self.f.line_slice(1, len_)
                if self.started:
                    var rec = Record(self.header, self.buf[0:n].clone())
                    self.header = h
                    return Some(rec)
                self.header = h
                self.started = true
                continue
            if not self.started:
                continue
            if n + len_ > len(self.buf):
                var cap = len(self.buf)
                while cap < n + len_:
                    cap = cap * 2
                var grown: ndarray[uint8, 1] = ndarray(cap, uint8(0))
                grown[0:n] = self.buf[0:n]
                self.buf = move grown
            for i in range(len_):
                self.buf[n + i] = code_of(self.f.line_byte(i))
            n += len_
        if not self.started:
            return None
        return Some(Record(self.header, self.buf[0:n].clone()))

def open_fasta(path: str) -> FastaReader throws IoError:
    """A FASTA file opened for reading record by record.

    path: the file (gzip, BGZF or plain text).
    returns: the reader.
    throws IoError: the file cannot be opened.
    """
    var f = gz_open(path, "r")?
    return FastaReader(move f)

def genus_of(header: str) -> str:
    """The genus a RefSeq header names: the first word after the accession
    ("Candidatus" passed over, brackets and quotes removed); the host's
    for a plasmid or a phage ("Escherichia phage T4").

    header: the header without its '>'.
    returns: the genus ("" when the header has a single word).
    """
    var words = header.split(" ")
    var k = 1
    if words.len() > 2 and words[1] == "Candidatus":
        k = 2
    if words.len() <= k:
        return ""
    return words[k].replace("[", "").replace("]", "").replace("'", "")

def unknown_share(codes: ndarray[uint8, 1], lo: int, n: int) -> float:
    """The share of a window coded N.

    codes: the sequence.
    lo: the window's start.
    n: its length.
    returns: the share of CODE_N among codes[lo .. lo + n].
    """
    var k = 0
    for i in range(lo, lo + n):
        if int(codes[i]) == CODE_N:
            k += 1
    return float(k) / float(n)
