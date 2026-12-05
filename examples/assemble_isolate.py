import gzip
import sys

from fastbio.kernels.genomics import assemble, ResistanceDB, resistance_scan


def read_fastq(path):
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "rt") as f:
        for i, line in enumerate(f):
            if i % 4 == 1:
                yield line.strip()


reads = list(read_fastq(sys.argv[1]))
asm = assemble(reads, k=31, min_count=3)
print(asm.summary())

db = ResistanceDB.from_fasta("data/card_nucleotide.fasta", k=21)
for hit in resistance_scan(asm.contigs, db):
    print(f"{hit.gene:<20} {hit.drug_class:<24} coverage={hit.coverage:.1%}")
