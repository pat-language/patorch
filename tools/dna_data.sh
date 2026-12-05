#!/bin/sh
# dna_data.sh DIR: the public data of examples/dna.pat, from NCBI RefSeq,
# into DIR:
#   chromosome.fna.gz  one complete genome per bacterial genus (up to
#                      GENERA, the genera in a fixed pseudo-random order),
#                      chromosomes only (plasmid records left out)
#   plasmid.fna.gz     RefSeq plasmids (release file plasmid.1.1)
#   phage.fna.gz       RefSeq viral genomes whose name says phage
# The FASTA headers keep NCBI's description; the first word after the
# accession is the genus (of the host, for a plasmid or a phage), which
# examples/dna.pat splits train and test by.
set -e
dir=${1:?usage: dna_data.sh DIR}
genera=${GENERA:-300}
mkdir -p "$dir"
cd "$dir"
base=https://ftp.ncbi.nlm.nih.gov
[ -f plasmid.fna.gz ] || curl -sSf -o plasmid.fna.gz "$base/refseq/release/plasmid/plasmid.1.1.genomic.fna.gz"
if [ ! -f phage.fna.gz ]; then
    curl -sSf -o viral.fna.gz "$base/refseq/release/viral/viral.1.1.genomic.fna.gz"
    gzip -dc viral.fna.gz | awk '/^>/ { keep = ($0 ~ / phage /) } keep' | gzip -c > phage.fna.gz
    rm viral.fna.gz
fi
if [ ! -f chromosome.fna.gz ]; then
    [ -f assembly_summary.txt ] || curl -sSf -o assembly_summary.txt "$base/genomes/refseq/bacteria/assembly_summary.txt"
    # complete genomes; one per genus (the first listed); genera ordered by
    # the md5 of their name
    awk -F'\t' '$12 == "Complete Genome" && $20 != "na" { split($8, w, " "); g = w[1]; gsub(/[\[\]]/, "", g); if (!(g in seen)) { seen[g] = 1; print g "\t" $20 } }' assembly_summary.txt > genera.tsv
    while IFS="$(printf '\t')" read -r g url; do
        printf '%s\t%s\t%s\n' "$(printf '%s' "$g" | md5 -q 2>/dev/null || printf '%s' "$g" | md5sum | cut -c1-32)" "$g" "$url"
    done < genera.tsv | sort | head -n "$genera" > chosen.tsv
    : > chromosome.part
    while IFS="$(printf '\t')" read -r h g url; do
        name=$(basename "$url")
        curl -sSf "$url/${name}_genomic.fna.gz" | gzip -dc | awk '/^>/ { keep = ($0 !~ /plasmid/) } keep' >> chromosome.part
    done < chosen.tsv
    gzip -c chromosome.part > chromosome.fna.gz
    rm chromosome.part
fi
for f in chromosome plasmid phage; do
    printf '%s: %s records\n' "$f" "$(gzip -dc $f.fna.gz | grep -c '^>')"
done
