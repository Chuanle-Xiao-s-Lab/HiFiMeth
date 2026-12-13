#!/usr/bin/env python3
"""Python port of extract_cpg_train_samples_asym.cpp.
Requires pysam (pip install pysam). Binary layout: little-endian 64-bit C++ ABI.
"""
import argparse
import struct
import sys
import gzip
from array import array
from pathlib import Path

SAMPLE = struct.Struct("<iiQi4x")
OFFSET = struct.Struct("<iiQii")
FOOTER = struct.Struct("<QQ")
BASE = dict(zip("ACGTN", range(5)))
COMP = str.maketrans("ACGTN", "TGCAN")


def load_reference(path):
    refs = {}
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt") as stream:
        name, parts = None, []
        for line in stream:
            if line.startswith(">"):
                if name is not None and parts:
                    refs[name] = "".join(parts).upper()
                name, parts = line[1:].split()[0], []
            else:
                parts.append(line.strip())
        if name is not None and parts:
            refs[name] = "".join(parts).upper()
    return refs


def load_bismark(path, refs):
    mods = {name: {} for name in refs}
    with open(path) as stream:
        for line in stream:
            chrom, start, end, freq, pc, nc = line.rstrip("\n").split("\t")[:6]
            start, end, pc, nc = map(int, (start, end, pc, nc))
            if end != start + 1 or not 0 <= start < len(refs[chrom]):
                raise ValueError("Invalid Bismark coordinate: " + line)
            mods[chrom][start] = pc / (pc + nc) if pc + nc else float("nan")
    return mods


def kmer_hash(seq, offset):
    if offset < 6 or offset + 7 > len(seq):
        return None
    h = 0
    for base in seq[offset-6:offset+7]:
        h = (h << 2) | BASE[base]
    return h


def mapped_sites(read, seq, ref):
    """Reproduce adjacent CG/CG alignment columns, including both strands."""
    cigar = read.cigartuples or []
    q = cigar[0][1] if cigar and cigar[0][0] == 4 else 0
    s = read.reference_start
    previous = None
    for op, length in cigar:
        if op in (0, 7, 8):
            for _ in range(length):
                current = (seq[q], ref[s])
                if previous == ("C", "C") and current == ("G", "G"):
                    for qi, si in ((q-1, s-1), (q, s)):
                        yield (len(seq)-1-qi if read.is_reverse else qi), si
                previous = current
                q += 1
                s += 1
        elif op == 1:
            q += length
            previous = None
        elif op in (2, 3):
            s += length
            previous = None
        elif op in (4, 5, 6):
            continue
        else:
            raise ValueError(f"Unsupported CIGAR operation: {op}")


def valid_kinetics(read, size):
    for tag in ("fi", "ri", "fp", "rp"):
        if not read.has_tag(tag):
            return False
        value = read.get_tag(tag)
        if not isinstance(value, array) or len(value) != size:
            return False
        if value.typecode not in ("B", "H"):
            raise ValueError(f"Invalid kinetic tag subtype: {tag}")
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("reference", "bismark", "bam", "offset", "output_prefix"):
        parser.add_argument(name)
    args = parser.parse_args()
    import pysam
    refs = load_reference(args.reference)
    mods = load_bismark(args.bismark, refs)
    pos, neg = [], []
    with open(args.offset, "rb") as offsets, pysam.AlignmentFile(args.bam, "rb", threads=16) as bam:
        size = Path(args.offset).stat().st_size
        if size < FOOTER.size or (size - FOOTER.size) % OFFSET.size:
            raise ValueError("Invalid offsets file size")
        count = (size - FOOTER.size) // OFFSET.size
        for qid, read in enumerate(bam.fetch(until_eof=True)):
            if qid >= count:
                raise ValueError("More BAM records than offsets")
            rid, read_size, _, _, _ = OFFSET.unpack(offsets.read(OFFSET.size))
            if rid != qid:
                raise ValueError(f"Offset read ID mismatch: {rid} != {qid}")
            if not read_size or read.flag & (4 | 256 | 2048):
                continue
            seq = read.query_sequence or ""
            if any(b not in BASE for b in seq):
                raise ValueError(f"Unsupported BAM base in {read.query_name}")
            ref = refs[read.reference_name]
            if not valid_kinetics(read, len(seq)):
                continue
            rc = seq.translate(COMP)[::-1]
            fwd, rev = (rc, seq) if read.is_reverse else (seq, rc)
            for qoff, soff in mapped_sites(read, seq, ref):
                freq = mods[read.reference_name].get(soff)
                if freq is None:
                    continue
                h = kmer_hash(fwd, qoff) if fwd[qoff] == "C" else kmer_hash(rev, len(seq)-1-qoff)
                if h is None:
                    continue
                if freq < 0.5:
                    neg.append((qid, qoff, h, 0))
                elif freq >= 0.5:
                    pos.append((qid, qoff, h, min(int(255 * freq), 255)))
    for suffix, records in (("pos", pos), ("neg", neg)):
        if not records:
            continue  # C++ does not create an empty output file.
        records.sort(key=lambda r: r[2])
        path = f"{args.output_prefix}.{suffix}.samples"
        with open(path, "wb") as out:
            for record in records:
                out.write(SAMPLE.pack(*record))
        print(f"Dump {len(records)} {suffix} samples to {path}", file=sys.stderr)


if __name__ == "__main__":
    main()
