"""Curate Open-Access Deduplicated Natural Product Candidate Bank (Pillar 1).

Consolidates:
1. COCONUT 2.0 (Collection of Open Natural Products - CC0)
2. LOTUS (Natural Products occurrences database - CC0)
3. ChEBI (Chemical Entities of Biological Interest - CC-BY 4.0)
4. LIPID MAPS LMSD (Lipid Maps Structure Database - CC-BY 4.0)
5. NPAtlas (Natural Products Atlas - CC-BY 4.0, 100% literature DOIs/PMIDs)
6. FooDB (Food & Botanical Secondary Metabolites - Open Access)
7. HMDB 5.0 (Human Metabolome Database - Open/Free biological metabolites)
8. CASMI26 Natural Product Knowledge Table (LOTUS + NPAtlas + PubChem/PubMed citations)
9. PubChem Literature Top-250k (extra_pubchem, indexed by PubMed articles)
10. PubChemLite CC0 (pubchemlite_structures, exposome & biological metabolomics standard)

Output:
data/curated/natural_products_candidate_bank.parquet
Indexed and sorted by monoisotopic_mass for O(log N) binary search.
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors

ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = ROOT / "data/curated/natural_products_candidate_bank.parquet"


def _process_chunk_smiles(smiles_chunk: list[str]) -> list[tuple[float, str]]:
    """Compute exact monoisotopic neutral mass and formula with RDKit."""
    results = []
    for s in smiles_chunk:
        try:
            m = Chem.MolFromSmiles(s)
            if m is not None:
                mass = Descriptors.ExactMolWt(m)
                formula = rdMolDescriptors.CalcMolFormula(m)
                results.append((mass, formula))
            else:
                results.append((float("nan"), ""))
        except Exception:
            results.append((float("nan"), ""))
    return results


def curate(
    coconut_path: str = "/tmp/coconut/coconut_pure_shard_01.parquet",
    chebi_lmsd_path: str = "/tmp/chebi_lmsd/bio_structures.parquet",
    lotus_path: str = "/tmp/lotus/candidates_lotus.parquet",
    npatlas_path: str = "/tmp/expansion_sources/npatlas/NPAtlas_download_2024_09.tsv",
    foodb_path: str = "/tmp/expansion_sources/foodb/Compound.csv",
    hmdb_path: str = "/tmp/expansion_sources/hmdb/*.parquet",
    kt_path: str = "/tmp/expansion_sources/knowledge_table/natural_products.parquet",
    pubchem_lit_path: str = "/tmp/expansion_sources/pubchem_candidates/extra_pubchem.parquet",
    pubchemlite_path: str = "/tmp/expansion_sources/pubchem_candidates/pubchemlite_structures.parquet",
    output_path: Path = OUT_PATH,
    n_workers: int = 8,
) -> Path:
    t0 = time.time()
    print("=" * 75)
    print("Curating Expanded Natural Product Candidate Bank (Pillar 1 V3)")
    print("=" * 75)

    dfs = []

    # 1. Ingest COCONUT
    if os.path.exists(coconut_path):
        print(f"\n1. Ingesting COCONUT from {coconut_path}...")
        df_c = pl.read_parquet(coconut_path).select([
            pl.col("smiles").cast(pl.String),
            pl.col("inchikey14").cast(pl.String),
            pl.lit("COCONUT").alias("source"),
            pl.lit(0).cast(pl.Int64).alias("pubmed_articles"),
            pl.lit(0).cast(pl.Int32).alias("lotus_refs"),
        ])
        dfs.append(df_c)
        print(f"   Loaded {len(df_c):,} COCONUT records.")

    # 2. Ingest ChEBI & LMSD
    if os.path.exists(chebi_lmsd_path):
        print(f"\n2. Ingesting ChEBI & LMSD from {chebi_lmsd_path}...")
        df_b = pl.read_parquet(chebi_lmsd_path).select([
            pl.col("smiles").cast(pl.String),
            pl.col("inchikey14").cast(pl.String),
            pl.when(pl.col("source").str.contains("LIPID"))
            .then(pl.lit("LMSD"))
            .otherwise(pl.lit("ChEBI"))
            .alias("source"),
            pl.lit(0).cast(pl.Int64).alias("pubmed_articles"),
            pl.lit(0).cast(pl.Int32).alias("lotus_refs"),
        ])
        dfs.append(df_b)
        print(f"   Loaded {len(df_b):,} ChEBI/LMSD records.")

    # 3. Ingest LOTUS
    if os.path.exists(lotus_path):
        print(f"\n3. Ingesting LOTUS from {lotus_path}...")
        df_l = pl.read_parquet(lotus_path).select([
            pl.col("smiles").cast(pl.String),
            pl.col("inchikey14").cast(pl.String),
            pl.lit("LOTUS").alias("source"),
            pl.lit(0).cast(pl.Int64).alias("pubmed_articles"),
            pl.lit(0).cast(pl.Int32).alias("lotus_refs"),
        ])
        dfs.append(df_l)
        print(f"   Loaded {len(df_l):,} LOTUS records.")

    # 4. Ingest NPAtlas
    if os.path.exists(npatlas_path):
        print(f"\n4. Ingesting NPAtlas from {npatlas_path}...")
        df_npa_raw = pl.read_csv(npatlas_path, separator="\t", ignore_errors=True)
        df_npa = df_npa_raw.filter(
            pl.col("compound_smiles").is_not_null() & (pl.col("compound_smiles") != "")
        ).select([
            pl.col("compound_smiles").alias("smiles"),
            pl.col("compound_inchikey").str.slice(0, 14).alias("inchikey14"),
            pl.lit("NPAtlas").alias("source"),
            pl.when(pl.col("original_reference_pmid").is_not_null())
            .then(pl.lit(1))
            .otherwise(pl.lit(0))
            .cast(pl.Int64)
            .alias("pubmed_articles"),
            pl.lit(1).cast(pl.Int32).alias("lotus_refs"),
        ])
        dfs.append(df_npa)
        print(f"   Loaded {len(df_npa):,} NPAtlas records.")

    # 5. Ingest FooDB
    if os.path.exists(foodb_path):
        print(f"\n5. Ingesting FooDB from {foodb_path}...")
        df_foo_raw = pl.read_csv(foodb_path, ignore_errors=True)
        df_foo = df_foo_raw.filter(
            pl.col("cas_number").is_not_null()
            & (pl.col("cas_number") != "")
            & pl.col("moldb_smiles").is_not_null()
            & (pl.col("moldb_smiles").str.len_chars() >= 14)
        ).select([
            pl.col("cas_number").alias("smiles"),
            pl.col("moldb_smiles").str.slice(0, 14).alias("inchikey14"),
            pl.lit("FooDB").alias("source"),
            pl.lit(0).cast(pl.Int64).alias("pubmed_articles"),
            pl.lit(0).cast(pl.Int32).alias("lotus_refs"),
        ])
        dfs.append(df_foo)
        print(f"   Loaded {len(df_foo):,} FooDB records.")

    # 6. Ingest HMDB
    hmdb_matches = list(Path("/tmp/expansion_sources/hmdb").glob("*.parquet"))
    if hmdb_matches:
        print(f"\n6. Ingesting HMDB from {len(hmdb_matches)} parquet files...")
        df_hmdb_raw = pl.read_parquet("/tmp/expansion_sources/hmdb/*.parquet")
        df_hmdb = df_hmdb_raw.filter(
            pl.col("smiles").is_not_null() & (pl.col("smiles") != "")
        ).select([
            pl.col("smiles").alias("smiles"),
            pl.col("inchikey14").alias("inchikey14"),
            pl.lit("HMDB").alias("source"),
            pl.lit(0).cast(pl.Int64).alias("pubmed_articles"),
            pl.lit(0).cast(pl.Int32).alias("lotus_refs"),
        ])
        dfs.append(df_hmdb)
        print(f"   Loaded {len(df_hmdb):,} HMDB records.")

    # 7. Ingest Knowledge Table (LOTUS + NPAtlas + PubChem/PubMed)
    if os.path.exists(kt_path):
        print(f"\n7. Ingesting Knowledge Table from {kt_path}...")
        df_kt_raw = pl.read_parquet(kt_path)
        df_kt = df_kt_raw.filter(
            pl.col("smiles").is_not_null() & (pl.col("smiles") != "")
        ).select([
            pl.col("smiles").alias("smiles"),
            pl.col("ik14").alias("inchikey14"),
            pl.lit("NP_Knowledge").alias("source"),
            pl.col("pubmed_articles").fill_null(0).cast(pl.Int64).alias("pubmed_articles"),
            pl.col("n_references").fill_null(0).cast(pl.Int32).alias("lotus_refs"),
        ])
        dfs.append(df_kt)
        print(f"   Loaded {len(df_kt):,} Knowledge Table records.")

    # 8. Ingest PubChem Literature (top 250k compounds ranked by PubMed citations)
    if os.path.exists(pubchem_lit_path):
        print(f"\n8. Ingesting PubChem Literature from {pubchem_lit_path}...")
        df_ep = pl.read_parquet(pubchem_lit_path).select([
            pl.col("smiles").cast(pl.String),
            pl.col("pool_key").cast(pl.String).alias("inchikey14"),
            pl.lit("PubChem_Lit").alias("source"),
            pl.col("n_pmid").cast(pl.Int64).alias("pubmed_articles"),
            pl.lit(0).cast(pl.Int32).alias("lotus_refs"),
        ])
        dfs.append(df_ep)
        print(f"   Loaded {len(df_ep):,} PubChem Literature records.")

    # 9. Ingest PubChemLite CC0 (347k metabolomics & exposomics standard)
    if os.path.exists(pubchemlite_path):
        print(f"\n9. Ingesting PubChemLite from {pubchemlite_path}...")
        df_pl = pl.read_parquet(pubchemlite_path).select([
            pl.col("smiles").cast(pl.String),
            pl.col("key").cast(pl.String).alias("inchikey14"),
            pl.lit("PubChemLite").alias("source"),
            pl.lit(0).cast(pl.Int64).alias("pubmed_articles"),
            pl.lit(0).cast(pl.Int32).alias("lotus_refs"),
        ])
        dfs.append(df_pl)
        print(f"   Loaded {len(df_pl):,} PubChemLite records.")

    # 10. Concatenate and filter valid keys
    print("\n10. Merging and deduplicating by InChIKey14...")
    df_all = pl.concat(dfs)
    total_raw = len(df_all)
    df_all = df_all.filter(
        pl.col("smiles").is_not_null()
        & pl.col("inchikey14").is_not_null()
        & (pl.col("inchikey14").str.len_chars() == 14)
    )
    print(f"    Filtered valid records: {len(df_all):,} / {total_raw:,}")

    # Group by inchikey14
    agg_df = df_all.group_by("inchikey14").agg([
        pl.col("smiles").first().alias("smiles"),
        pl.col("source").unique().alias("sources"),
        pl.col("pubmed_articles").max().alias("pubmed_articles"),
        pl.col("lotus_refs").max().alias("literature_references"),
        pl.len().alias("raw_mentions"),
    ])
    n_unique = len(agg_df)
    print(f"    Found {n_unique:,} unique InChIKey14 molecular skeletons!")

    # Expand source flags
    agg_df = agg_df.with_columns([
        pl.col("sources").list.contains("COCONUT").alias("in_coconut"),
        pl.col("sources").list.contains("LOTUS").alias("in_lotus"),
        pl.col("sources").list.contains("ChEBI").alias("in_chebi"),
        pl.col("sources").list.contains("LMSD").alias("in_lmsd"),
        pl.col("sources").list.contains("NPAtlas").alias("in_npatlas"),
        pl.col("sources").list.contains("FooDB").alias("in_foodb"),
        pl.col("sources").list.contains("HMDB").alias("in_hmdb"),
        pl.col("sources").list.contains("PubChem_Lit").alias("in_pubchem_lit"),
        pl.col("sources").list.contains("PubChemLite").alias("in_pubchemlite"),
        pl.col("sources").list.len().cast(pl.UInt8).alias("source_count"),
        (
            (pl.col("literature_references") > 0)
            | (pl.col("pubmed_articles") > 0)
            | pl.col("sources").list.contains("NPAtlas")
            | pl.col("sources").list.contains("LOTUS")
            | pl.col("sources").list.contains("PubChem_Lit")
        ).alias("is_literature_confirmed"),
        pl.col("sources").list.join(";").alias("sources_str"),
    ]).drop("sources").rename({"sources_str": "sources"})

    # 11. Compute exact monoisotopic neutral masses in parallel
    print(f"\n11. Computing RDKit exact monoisotopic masses across {n_unique:,} structures (using {n_workers} workers)...")
    smiles_list = agg_df["smiles"].to_list()
    chunk_size = 20000
    chunks = [smiles_list[i:i + chunk_size] for i in range(0, len(smiles_list), chunk_size)]

    with mp.Pool(processes=n_workers) as pool:
        chunk_results = pool.map(_process_chunk_smiles, chunks)

    all_mass_form = [item for sublist in chunk_results for item in sublist]
    masses = [x[0] for x in all_mass_form]
    formulas = [x[1] for x in all_mass_form]

    agg_df = agg_df.with_columns([
        pl.Series("monoisotopic_mass", masses, dtype=pl.Float64),
        pl.Series("formula", formulas, dtype=pl.String),
    ])

    # Filter invalid masses
    valid_df = agg_df.filter(
        pl.col("monoisotopic_mass").is_not_nan() &
        (pl.col("monoisotopic_mass") > 0.0)
    )
    print(f"    Valid structures with computed mass: {len(valid_df):,} / {n_unique:,}")

    # 12. Sort by monoisotopic mass for sub-millisecond searchsorted
    print("\n12. Sorting by monoisotopic_mass ascending...")
    final_df = valid_df.sort("monoisotopic_mass")

    # Select final canonical schema
    schema_cols = [
        "inchikey14",
        "smiles",
        "formula",
        "monoisotopic_mass",
        "source_count",
        "in_coconut",
        "in_lotus",
        "in_chebi",
        "in_lmsd",
        "in_npatlas",
        "in_foodb",
        "in_hmdb",
        "in_pubchem_lit",
        "in_pubchemlite",
        "is_literature_confirmed",
        "literature_references",
        "pubmed_articles",
        "sources",
        "raw_mentions",
    ]
    final_df = final_df.select(schema_cols)

    # 13. Write Parquet
    output_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"\n13. Writing Parquet to {output_path}...")
    final_df.write_parquet(output_path, compression="zstd")
    file_size_mb = os.path.getsize(output_path) / (1024 * 1024)

    t1 = time.time()
    print("=" * 75)
    print(f"CURATION COMPLETE in {t1 - t0:.1f} s!")
    print(f"Output: {output_path}")
    print(f"Size: {file_size_mb:.2f} MB")
    print(f"Total Unique Molecules: {len(final_df):,}")
    print(f"Mass range: {final_df['monoisotopic_mass'].min():.4f} - {final_df['monoisotopic_mass'].max():.4f} Da")
    print(f"Multi-source confirmed: {(final_df['source_count'] > 1).sum():,} molecules")
    print(f"Literature confirmed: {final_df['is_literature_confirmed'].sum():,} molecules")
    print("=" * 75)

    return output_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Curate Expanded Natural Product Candidate Bank")
    parser.add_argument("--coconut", default="/tmp/coconut/coconut_pure_shard_01.parquet")
    parser.add_argument("--chebi-lmsd", default="/tmp/chebi_lmsd/bio_structures.parquet")
    parser.add_argument("--lotus", default="/tmp/lotus/candidates_lotus.parquet")
    parser.add_argument("--npatlas", default="/tmp/expansion_sources/npatlas/NPAtlas_download_2024_09.tsv")
    parser.add_argument("--foodb", default="/tmp/expansion_sources/foodb/Compound.csv")
    parser.add_argument("--hmdb", default="/tmp/expansion_sources/hmdb/*.parquet")
    parser.add_argument("--kt", default="/tmp/expansion_sources/knowledge_table/natural_products.parquet")
    parser.add_argument("--pubchem-lit", default="/tmp/expansion_sources/pubchem_candidates/extra_pubchem.parquet")
    parser.add_argument("--pubchemlite", default="/tmp/expansion_sources/pubchem_candidates/pubchemlite_structures.parquet")
    parser.add_argument("--output", default=str(OUT_PATH))
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    curate(
        coconut_path=args.coconut,
        chebi_lmsd_path=args.chebi_lmsd,
        lotus_path=args.lotus,
        npatlas_path=args.npatlas,
        foodb_path=args.foodb,
        hmdb_path=args.hmdb,
        kt_path=args.kt,
        pubchem_lit_path=args.pubchem_lit,
        pubchemlite_path=args.pubchemlite,
        output_path=Path(args.output),
        n_workers=args.workers,
    )
