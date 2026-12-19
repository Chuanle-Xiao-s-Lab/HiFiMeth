#!/usr/bin/env python3
"""Merge training samples, offsets and binary features with reproducible per-hash balancing.
Input .pos.samples and .neg.samples must each be sorted by ascending hash.

Binary inputs: Linux x86-64 C++ ABI, little endian.
Outputs: the original select_chh_samples.cpp text formats.
"""
import argparse
import heapq
import random
import shutil
from contextlib import ExitStack
from itertools import groupby
from operator import itemgetter
import struct
import sys
from pathlib import Path

SAMPLE = struct.Struct("<iiQi4x")  # qid, qoff, hash, label, padding
OFFSET = struct.Struct("<iiQii")  # read_id, read_size, offset, fn, rn
FOOTER = struct.Struct("<QQ")     # num_reads, num_bases
CHUNK_SIZE = 65536
MAX_SAMPLE_CNT = 500  # mod_aux.hpp: kMaxSampleCnt
INVALID_HASH = (1 << 64) - 1  # mod_aux.hpp: kInvalidHashValue
RANDOM_SEED = 42


def iter_records(stream, layout, count):
    while count:
        n = min(count, CHUNK_SIZE)
        data = stream.read(n * layout.size)
        if len(data) != n * layout.size:
            raise ValueError(f"Truncated binary file: {stream.name}")
        yield from layout.iter_unpack(data)
        count -= n


def merge_offsets(path, out, read_id_offset, base_offset):
    with path.open("rb") as src:
        size = path.stat().st_size
        if size < FOOTER.size or (size - FOOTER.size) % OFFSET.size:
            raise ValueError(f"Invalid offsets file size: {path}")
        src.seek(-FOOTER.size, 2)
        num_reads, num_bases = FOOTER.unpack(src.read(FOOTER.size))
        if num_reads != (size - FOOTER.size) // OFFSET.size:
            raise ValueError(f"Invalid offsets footer: {path}")
        src.seek(0)
        for rid, length, offset, fn, rn in iter_records(src, OFFSET, num_reads):
            if not 0 <= rid < num_reads or length < 0 or offset + length > num_bases:
                raise ValueError(f"Invalid read offset record: {path}, read {rid}")
            out.write(f"{offset + base_offset}\t{rid + read_id_offset}\t"
                      f"{length}\t{fn}\t{rn}\n")
    return num_reads, num_bases


def sample_count(path):
    size = path.stat().st_size
    if size % SAMPLE.size:
        raise ValueError(f"Invalid sample file size: {path}")
    return size // SAMPLE.size


def sample_stream(src, count, read_id_offset, num_reads, positive):
    previous = -1
    for qid, qoff, h, label in iter_records(src, SAMPLE, count):
        if not 0 <= qid < num_reads or qoff < 0:
            raise ValueError(f"Invalid sample coordinates: {src.name}, read {qid}")
        if h < previous:
            raise ValueError(f"Samples must be sorted by hash: {src.name}, {h} after {previous}")
        previous = h
        if h == INVALID_HASH:
            continue
        yield h, positive, qid + read_id_offset, 2 * qoff + int(label > 0)


def merge_samples(inputs, out):
    # Reset on every invocation, including repeated calls in one interpreter.
    rng = random.Random(RANDOM_SEED)
    selected = 0
    by_hash = itemgetter(0)
    with ExitStack() as stack:
        streams = [
            sample_stream(stack.enter_context(path.open("rb")), count, rid, nr, positive)
            for path, count, rid, nr, positive in inputs if count
        ]
        merged = heapq.merge(*streams, key=by_hash)
        for _, group in groupby(merged, key=by_hash):
            # Reservoir sampling keeps at most MAX_SAMPLE_CNT records per class.
            # A uniform subset of a uniform reservoir is also uniform.
            buckets = ([], [])
            counts = [0, 0]
            for _, positive, qid, encoded in group:
                bucket = buckets[positive]
                counts[positive] += 1
                if len(bucket) < MAX_SAMPLE_CNT:
                    bucket.append((qid, encoded))
                else:
                    index = rng.randrange(counts[positive])
                    if index < MAX_SAMPLE_CNT:
                        bucket[index] = (qid, encoded)

            take = min(counts[0], counts[1], MAX_SAMPLE_CNT)
            if not take:
                continue
            for positive in (True, False):
                bucket = buckets[positive]
                if counts[positive] > take:
                    rng.shuffle(bucket)
                for i in range(take):
                    qid, encoded = bucket[i]
                    out.write(f"{qid}\t{encoded}\n")
            selected += take
    return selected


def select_training_samples(features_dir, samples_dir, output_prefix, names):
    sample_inputs = []
    features_dir = Path(features_dir)
    samples_dir = Path(samples_dir)
    features_path = Path(str(output_prefix) + ".features")
    offsets_path = Path(str(output_prefix) + ".offsets")
    samples_path = Path(str(output_prefix) + ".samples")
    if not names:
        raise ValueError("At least one dataset is required")
    if len(set(names)) != len(names):
        raise ValueError("Duplicate dataset names")

    sources = [
        (name, features_dir / (name + ".features"),
         features_dir / (name + ".offsets"),
         samples_dir / (name + ".pos.samples"),
         samples_dir / (name + ".neg.samples"))
        for name in names
    ]
    # Check for missing inputs and prevent accidental input truncation.
    inputs = set()
    for _, *paths in sources:
        for path in paths:
            if not path.is_file():
                raise FileNotFoundError(path)
            inputs.add(path.resolve())
    outputs = {features_path.resolve(), offsets_path.resolve(), samples_path.resolve()}
    if len(outputs) != 3 or outputs & inputs:
        raise ValueError("Output paths overlap input files or each other")

    read_id_offset = base_offset = total_pos = total_neg = 0
    with features_path.open("wb") as features_out, \
         offsets_path.open("w") as offsets_out, \
         samples_path.open("w") as samples_out:
        for name, features, offsets, pos, neg in sources:
            nr, nb = merge_offsets(offsets, offsets_out, read_id_offset, base_offset)
            # Each base occupies five bytes in the feature file.
            if features.stat().st_size != 5 * nb:
                raise ValueError(f"Feature file size does not match offsets: {features}")
            # Concatenate raw bytes in exactly the same order as offsets.
            with features.open("rb") as features_in:
                shutil.copyfileobj(features_in, features_out, length=8 * 1024 * 1024)
            pc, nc = sample_count(pos), sample_count(neg)
            sample_inputs.append((pos, pc, read_id_offset, nr, True))
            sample_inputs.append((neg, nc, read_id_offset, nr, False))
            print(f"{name}: reads={nr:,}, bases={nb:,}, "
                  f"positive={pc:,}, negative={nc:,}", file=sys.stderr)
            read_id_offset += nr
            base_offset += nb
            total_pos += pc
            total_neg += nc
        selected = merge_samples(sample_inputs, samples_out)

    print(f"Input samples: positive={total_pos:,}, negative={total_neg:,}", file=sys.stderr)
    total_pos = total_neg = selected
    print(f"Total reads: {read_id_offset:,}\nTotal bases: {base_offset:,}\n"
          f"Positive samples: {total_pos:,}\nNegative samples: {total_neg:,}\n"
          f"Total samples: {total_pos + total_neg:,}", file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("features_dir")
    parser.add_argument("samples_dir")
    parser.add_argument("output_prefix")
    parser.add_argument("main_list", help="Comma-separated dataset names")
    args = parser.parse_args()
    names = [name.strip() for name in args.main_list.split(",") if name.strip()]
    try:
        select_training_samples(args.features_dir, args.samples_dir, args.output_prefix, names)
    except (OSError, ValueError, struct.error) as exc:
        parser.exit(1, f"ERROR: {exc}\nDo not use incomplete output files.\n")


if __name__ == "__main__":
    main()