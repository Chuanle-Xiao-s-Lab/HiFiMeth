#!/usr/bin/env python3
"""Single-threaded port of extract_bam_train_features.cpp.

Requires pysam. Output ABI: little-endian Linux x86-64 (24-byte
ReadSigStats records and two 64-bit size_t values in the footer).
"""
import argparse
import struct
import sys
from array import array
from pathlib import Path

# struct ReadSigStats { int read_id; int read_size; size_t offset; int fn; int rn; };
OFFSET = struct.Struct("<iiQii")
FOOTER = struct.Struct("<QQ")
BASE_CODE = bytes.maketrans(b"ACGTN", bytes(range(5)))
COMPLEMENT = bytes.maketrans(b"ACGTN", b"TGCAN")


def encode_signal_value(value):
    """Encode raw frame counts using the original C++ Codec V1 rules."""
    value = min(952, value)
    if value >= 448:
        return (value - 448) // 8 + 192
    if value >= 192:
        return (value - 192) // 4 + 128
    if value >= 64:
        return (value - 64) // 2 + 64
    return value


# A lookup table avoids Python arithmetic for each raw signal.
FRAME_TO_CODE = bytes(encode_signal_value(i) for i in range(65536))


def extract_kinetics(read, tag, size):
    """Return uint8 kinetics; B:C is already encoded, B:S is raw."""
    try:
        values = read.get_tag(tag)
    except KeyError:
        raise ValueError(f"Missing kinetic tag {tag}") from None
    if not isinstance(values, array) or values.typecode not in ("B", "H"):
        raise ValueError(f"Tag {tag} must be a B:C or B:S array")
    if len(values) != size:
        raise ValueError(f"Tag {tag} length {len(values)} != read length {size}")
    if values.typecode == "B":
        return values.tobytes()
    return bytes(FRAME_TO_CODE[v] for v in values)


def extract_read_features(read):
    """Return (size, fn, rn, five byte arrays in output order)."""
    # BamQuerySequence::init rejects these records. The original caller
    # ignores its return value, which can reuse stale data. Fail explicitly.
    if read.is_secondary or read.is_supplementary:
        raise ValueError("Secondary/supplementary alignment is unsupported")

    seq = (read.query_sequence or "").encode("ascii")
    size = len(seq)
    if any(base not in b"ACGTN" for base in set(seq)):
        raise ValueError("Sequence contains a base other than A/C/G/T/N")
    if read.is_reverse:
        seq = seq.translate(COMPLEMENT)[::-1]
    seq = seq.translate(BASE_CODE)

    # Kinetic tags are in their respective native strand orientations.
    # Do not swap them when FLAG 0x10 is set.
    fi = extract_kinetics(read, "fi", size)
    fp = extract_kinetics(read, "fp", size)
    ri = extract_kinetics(read, "ri", size)[::-1]
    rp = extract_kinetics(read, "rp", size)[::-1]
    fn = int(read.get_tag("fn")) if read.has_tag("fn") else -1
    rn = int(read.get_tag("rn")) if read.has_tag("rn") else -1
    return size, fn, rn, (seq, fi, fp, ri, rp)


def extract_bam_train_features(reference_path, bam_path, output_prefix):
    import pysam

    # Preserve the original three positional arguments. The reference
    # database is constructed but never used by the C++ extraction logic.
    if not Path(reference_path).is_file():
        raise FileNotFoundError(f"Reference file not found: {reference_path}")

    feature_path = Path(str(output_prefix) + ".features")
    offset_path = Path(str(output_prefix) + ".offsets")
    inputs = {Path(reference_path).resolve(), Path(bam_path).resolve()}
    if feature_path.resolve() in inputs or offset_path.resolve() in inputs:
        raise ValueError("Output path overlaps an input file")
    if feature_path.resolve() == offset_path.resolve():
        raise ValueError("Output files must be distinct")

    num_reads = 0
    num_bases = 0

    with pysam.AlignmentFile(str(bam_path), "rb", threads=1,
                             check_sq=False) as bam, \
         feature_path.open("wb") as feature_out, \
         offset_path.open("wb") as offset_out:
        # Read in physical BAM order, including unmapped reads.
        # No BAM index is required.
        for read_id, read in enumerate(bam.fetch(until_eof=True)):
            try:
                size, fn, rn, features = extract_read_features(read)
                offset = num_bases if size else 0
                record = OFFSET.pack(read_id, size, offset, fn, rn)
            except (ValueError, TypeError, OverflowError, struct.error) as exc:
                raise ValueError(
                    f"Read {read_id} ({read.query_name}): {exc}"
                ) from exc

            offset_out.write(record)
            for channel in features:
                feature_out.write(channel)

            num_reads += 1
            num_bases += size
            if num_reads % 10000 == 0:
                print(f"{num_reads:10d} reads processed", file=sys.stderr)

        # Same footer as the destructor in the original C++ implementation.
        offset_out.write(FOOTER.pack(num_reads, num_bases))

    print(f"Dump features for {num_reads:,} reads "
          f"({num_bases:,} bases)", file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", help="Reference FASTA (retained for CLI compatibility)")
    parser.add_argument("bam", help="Input HiFi BAM")
    parser.add_argument("output_prefix", help="Prefix of .features and .offsets")
    args = parser.parse_args()
    try:
        extract_bam_train_features(args.reference, args.bam, args.output_prefix)
    except ImportError:
        parser.exit(1, "ERROR: pysam is required; install with python -m pip install pysam\n")
    except (OSError, ValueError, OverflowError, struct.error) as exc:
        parser.exit(1, f"ERROR: {exc}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
