import bisect
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests
from sklearn.model_selection import train_test_split

from cisrag.utils.logging import get_logger

log = get_logger("build_kb")

UCSC_API = "https://api.genome.ucsc.edu/getData/sequence"
LINK_WINDOW = 25_000
MAX_ENHANCERS_PER_GENE = 3
FETCH_WORKERS = 8


def parse_epdnew_fasta(path):
    entries = {}
    current_key, seq_lines = None, []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line.startswith(">"):
                if current_key:
                    entries[current_key] = "".join(seq_lines)
                parts = line[1:].split()
                current_key = parts[1]
                seq_lines = []
            else:
                seq_lines.append(line)
        if current_key:
            entries[current_key] = "".join(seq_lines)
    return entries


def parse_epdnew_bed(path):
    rows = []
    with open(path) as f:
        for line in f:
            chrom, start, end, name, score, strand = line.strip().split("\t")
            gene = name.rsplit("_", 1)[0]
            tss = int(start) if strand == "+" else int(end)
            rows.append(
                {
                    "epd_id": name,
                    "gene": gene,
                    "chrom": chrom,
                    "tss": tss,
                    "strand": strand,
                }
            )
    return pd.DataFrame(rows)


def build_promoter_table(fasta_path, bed_path):
    seqs = parse_epdnew_fasta(fasta_path)
    bed = parse_epdnew_bed(bed_path)
    bed["sequence"] = bed["epd_id"].map(seqs)
    bed = bed.dropna(subset=["sequence"])
    return bed


def parse_encode_bed(path):
    rows = []
    with open(path) as f:
        for line in f:
            chrom, start, end, dhs_id, ccre_id, cls = line.strip().split("\t")
            rows.append(
                {
                    "chrom": chrom,
                    "start": int(start),
                    "end": int(end),
                    "ccre_id": ccre_id,
                    "class": cls,
                }
            )
    return pd.DataFrame(rows)


def link_nearest_gene(encode_df, promoter_df, window=LINK_WINDOW):
    tss_by_chrom = defaultdict(list)
    for _, row in promoter_df.iterrows():
        tss_by_chrom[row["chrom"]].append((row["tss"], row["gene"]))
    for chrom in tss_by_chrom:
        tss_by_chrom[chrom].sort()

    positions_by_chrom = {
        chrom: [t for t, _ in entries] for chrom, entries in tss_by_chrom.items()
    }

    linked_genes, linked_dist = [], []
    for row in encode_df.itertuples():
        midpoint = (row.start + row.end) // 2
        entries = tss_by_chrom.get(row.chrom, [])
        positions = positions_by_chrom.get(row.chrom, [])

        if not entries:
            linked_genes.append(None)
            linked_dist.append(None)
            continue

        idx = bisect.bisect_left(positions, midpoint)
        candidates = []
        if idx < len(entries):
            candidates.append(entries[idx])
        if idx > 0:
            candidates.append(entries[idx - 1])

        best_gene, best_dist = None, None
        for tss, gene in candidates:
            dist = abs(tss - midpoint)
            if dist <= window and (best_dist is None or dist < best_dist):
                best_gene, best_dist = gene, dist

        linked_genes.append(best_gene)
        linked_dist.append(best_dist)

    encode_df = encode_df.copy()
    encode_df["gene"] = linked_genes
    encode_df["tss_distance"] = linked_dist
    return encode_df.dropna(subset=["gene"])


def cap_per_gene(df, max_per_gene=MAX_ENHANCERS_PER_GENE):
    return (
        df.sort_values("tss_distance")
        .groupby("gene", group_keys=False)
        .head(max_per_gene)
    )


def fetch_sequence(chrom, start, end, genome="hg38", retries=3):
    params = {"genome": genome, "chrom": chrom, "start": start, "end": end}
    for attempt in range(retries):
        try:
            r = requests.get(UCSC_API, params=params, timeout=10)
            r.raise_for_status()
            return r.json()["dna"].upper()
        except Exception as e:
            log.warning("fetch failed (%d/%d): %s", attempt + 1, retries, e)
    return None


def fetch_enhancer_sequences(encode_df):
    rows = list(encode_df.itertuples())
    total = len(rows)
    results = [None] * total
    done = 0

    def worker(i_row):
        i, row = i_row
        return i, fetch_sequence(row.chrom, row.start, row.end)

    with ThreadPoolExecutor(max_workers=FETCH_WORKERS) as pool:
        for i, seq in pool.map(worker, enumerate(rows)):
            results[i] = seq
            done += 1
            if done % 200 == 0:
                log.info("fetched %d/%d enhancer sequences", done, total)

    encode_df = encode_df.copy()
    encode_df["sequence"] = results
    return encode_df.dropna(subset=["sequence"])


def build(cfg):
    paths = cfg["paths"]

    fasta_path = Path(paths["data_raw"]) / "epdnew" / "Hs_EPDnew_nonTATA.fa.txt"
    epd_bed_path = Path(paths["data_raw"]) / "epdnew" / "human_epdnew_hUmYh.bed"
    encode_bed_path = Path(paths["data_raw"]) / "encode" / "GRCh38-cCREs.ELS.bed"

    log.info("building promoter table")
    promoter_df = build_promoter_table(fasta_path, epd_bed_path)
    log.info("promoters: %d rows, %d unique genes", len(promoter_df), promoter_df["gene"].nunique())

    log.info("parsing ENCODE ELS")
    encode_df = parse_encode_bed(encode_bed_path)
    log.info("ENCODE ELS raw rows: %d", len(encode_df))

    log.info("linking enhancers to nearest gene TSS (window=%d)", LINK_WINDOW)
    linked_df = link_nearest_gene(encode_df, promoter_df)
    log.info("linked: %d rows, %d unique genes", len(linked_df), linked_df["gene"].nunique())

    linked_df = cap_per_gene(linked_df)
    log.info("after cap (%d/gene): %d rows, %d unique genes", MAX_ENHANCERS_PER_GENE, len(linked_df), linked_df["gene"].nunique())

    log.info("fetching enhancer sequences from UCSC (%d workers)", FETCH_WORKERS)
    enhancer_df = fetch_enhancer_sequences(linked_df)
    log.info("enhancers with sequence: %d", len(enhancer_df))

    overlap_genes = sorted(set(promoter_df["gene"]) & set(enhancer_df["gene"]))
    log.info("genes with both promoter and enhancer entries: %d", len(overlap_genes))

    kb_genes, eval_genes = train_test_split(
        overlap_genes, test_size=0.2, random_state=cfg["project"]["seed"]
    )
    log.info("kb_genes: %d | eval_genes: %d", len(kb_genes), len(eval_genes))

    kb_promoters = promoter_df[promoter_df["gene"].isin(kb_genes)].assign(type="promoter")
    kb_enhancers = enhancer_df[enhancer_df["gene"].isin(kb_genes)].assign(type="enhancer")
    kb_df = pd.concat(
        [
            kb_promoters[["gene", "chrom", "sequence", "type"]],
            kb_enhancers[["gene", "chrom", "sequence", "type"]],
        ],
        ignore_index=True,
    )

    eval_promoters = promoter_df[promoter_df["gene"].isin(eval_genes)].assign(type="promoter")
    eval_enhancers = enhancer_df[enhancer_df["gene"].isin(eval_genes)].assign(type="enhancer")
    eval_df = pd.concat(
        [
            eval_promoters[["gene", "chrom", "sequence", "type"]],
            eval_enhancers[["gene", "chrom", "sequence", "type"]],
        ],
        ignore_index=True,
    )

    out_dir = Path(paths["data_processed"])
    out_dir.mkdir(parents=True, exist_ok=True)
    kb_df.to_csv(out_dir / "knowledge_base.csv", index=False)
    eval_df.to_csv(out_dir / "eval_genes.csv", index=False)

    log.info("saved knowledge_base.csv (%d rows), eval_genes.csv (%d rows)", len(kb_df), len(eval_df))
    return kb_df, eval_df


if __name__ == "__main__":
    from cisrag.utils.config import load_all

    build(load_all())