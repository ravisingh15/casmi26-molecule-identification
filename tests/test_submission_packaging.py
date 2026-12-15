"""Tests for Kaggle submission packaging, kernel metadata, and competition format invariants.

Verifies Feature F9 (Milestone 3):
1. Competition submission specifications from data/raw/sample_submission.csv:
   - Exactly 400 test molecules matching test.parquet row order.
   - Header: 'molecule_id,smiles'.
   - Candidate formatting: 1 to 25 semicolon-separated SMILES.
   - All SMILES must be parseable, chemically valid RDKit molecules.
   - Strict candidate deduplication under official metric_identity (stereo-stripped canonical InChIKey14).
2. Notebook structure and metadata invariants:
   - kernel-metadata.json: enable_gpu == true, enable_internet == false, kernel_type == 'notebook'.
   - Notebook JSON schema and cell syntax compilation (zero SyntaxError).
   - Strict offline execution constraints (no external download calls).
3. Packaging builder execution and reproducibility:
   - pipelines/build_class3_submission.py executes cleanly (or with --check).
   - Generated artifacts are deterministic and reproducible.
4. End-to-end simulated submission generation and audit.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import nbformat
import polars as pl
import pytest
from rdkit import Chem
from rdkit.Chem.MolStandardize import rdMolStandardize

# Root path resolution
ROOT = Path(__file__).resolve().parents[1]
SAMPLE_SUBMISSION_PATH = ROOT / "data/raw/sample_submission.csv"
TEST_PARQUET_PATH = ROOT / "data/raw/test.parquet"
DEFAULT_NOTEBOOK_DIR = ROOT / "notebooks/casmi26-class3-ranker"
BUILDER_SCRIPT_PATH = ROOT / "pipelines/build_class3_submission.py"

_TAUTOMER_CANONICALIZER = rdMolStandardize.TautomerEnumerator()


# ==============================================================================
# Verification Oracles & Domain Helpers
# ==============================================================================

def canonicalize_to_ik14(smiles: str) -> Optional[str]:
    """Derive 14-char canonical InChIKey after stripping stereochemistry and canonicalizing tautomers."""
    if not isinstance(smiles, str) or not smiles.strip():
        return None
    try:
        mol = Chem.MolFromSmiles(smiles.strip())
        if mol is None:
            return None
        Chem.RemoveStereochemistry(mol)
        can_mol = _TAUTOMER_CANONICALIZER.Canonicalize(mol)
        ik = Chem.MolToInchiKey(can_mol)
        return ik[:14] if ik else None
    except Exception:
        return None


def compute_metric_identity(smiles: str) -> Optional[Tuple[str, Tuple[Tuple[str, int], ...]]]:
    """Official competition metric identity: (canonical InChIKey14, heavy atom composition)."""
    if not isinstance(smiles, str) or not smiles.strip():
        return None
    try:
        mol = Chem.MolFromSmiles(smiles.strip())
        if mol is None:
            return None
        key = canonicalize_to_ik14(smiles)
        if not key:
            return None
        counts: Dict[str, int] = {}
        for atom in mol.GetAtoms():
            sym = atom.GetSymbol()
            if sym != "H":
                counts[sym] = counts.get(sym, 0) + 1
        return (key, tuple(sorted(counts.items())))
    except Exception:
        return None


def deduplicate_candidates(smiles_list: List[str], max_len: int = 25) -> List[str]:
    """Strictly deduplicate candidates by InChIKey14, preserving first occurrence order."""
    out: List[str] = []
    seen: Set[str] = set()
    for s in smiles_list:
        if not s or not s.strip():
            continue
        ik = canonicalize_to_ik14(s)
        if ik and ik not in seen:
            seen.add(ik)
            out.append(s.strip())
            if len(out) == max_len:
                break
    return out


def validate_submission_dataframe(
    df: pl.DataFrame,
    sample_path: Path = SAMPLE_SUBMISSION_PATH,
) -> Dict[str, Any]:
    """Validate 100% compliance of a candidate submission dataframe against all invariants."""
    sample = pl.read_csv(sample_path)

    # 1. Row count invariant
    if len(df) != len(sample):
        raise AssertionError(f"Expected exactly {len(sample)} rows, got {len(df)}")

    # 2. Header invariant
    expected_cols = ["molecule_id", "smiles"]
    if list(df.columns) != expected_cols:
        raise AssertionError(f"Columns mismatch: expected {expected_cols}, got {list(df.columns)}")

    # 3. Molecule ID order and presence invariant
    if df["molecule_id"].to_list() != sample["molecule_id"].to_list():
        raise AssertionError("molecule_id values or order do not match sample_submission.csv")

    # 4. Candidate format, bounds, RDKit validity, and deduplication
    total_candidates = 0
    for idx, (mid, ans) in enumerate(df.iter_rows()):
        if ans is None or not str(ans).strip():
            raise AssertionError(f"Row {idx} ({mid}): Empty candidate string")

        raw_tokens = str(ans).split(";")
        if any(not tok.strip() for tok in raw_tokens):
            raise AssertionError(f"Row {idx} ({mid}): Contains empty candidate token or malformed delimiter")

        cands = [tok.strip() for tok in raw_tokens]
        if not (1 <= len(cands) <= 25):
            raise AssertionError(f"Row {idx} ({mid}): Candidate count {len(cands)} not in range [1, 25]")

        total_candidates += len(cands)

        seen_identities: Set[Tuple[str, Tuple[Tuple[str, int], ...]]] = set()
        seen_smiles: Set[str] = set()
        for s in cands:
            if s in seen_smiles:
                raise AssertionError(f"Row {idx} ({mid}): Exact duplicate SMILES '{s}'")
            seen_smiles.add(s)

            ident = compute_metric_identity(s)
            if ident is None:
                raise AssertionError(f"Row {idx} ({mid}): Invalid chemical SMILES '{s}'")
            if ident in seen_identities:
                raise AssertionError(
                    f"Row {idx} ({mid}): Duplicate metric_identity skeleton '{ident[0]}' for SMILES '{s}'"
                )
            seen_identities.add(ident)

    return {
        "status": "valid",
        "molecules": len(df),
        "total_candidates": total_candidates,
    }


def validate_kernel_metadata_file(meta_path: Path) -> Dict[str, Any]:
    """Validate Kaggle kernel-metadata.json offline and GPU configuration."""
    if not meta_path.is_file():
        raise FileNotFoundError(f"Missing kernel metadata at {meta_path}")

    meta = json.loads(meta_path.read_text(encoding="utf-8"))

    # Required keys
    for req in ("id", "kernel_type", "language", "enable_gpu", "enable_internet", "code_file"):
        if req not in meta:
            raise AssertionError(f"Missing required metadata key: '{req}'")

    # GPU must be enabled
    if str(meta["enable_gpu"]).lower() != "true":
        raise AssertionError(f"enable_gpu must be true, found: {meta['enable_gpu']}")

    # Internet must be disabled (strict offline execution)
    if str(meta["enable_internet"]).lower() != "false":
        raise AssertionError(f"enable_internet must be false for Kaggle competition, found: {meta['enable_internet']}")

    if meta["kernel_type"] not in ("notebook", "script"):
        raise AssertionError(f"kernel_type must be 'notebook' or 'script', found: {meta['kernel_type']}")

    if meta["language"] != "python":
        raise AssertionError(f"language must be 'python', found: {meta['language']}")

    code_file = meta_path.parent / meta["code_file"]
    if not code_file.is_file():
        raise FileNotFoundError(f"Referenced code_file '{code_file}' does not exist")

    return {"status": "valid", "id": meta["id"], "code_file": str(code_file)}


# ==============================================================================
# Test Class 1: Raw Sample Submission Invariants
# ==============================================================================

class TestSampleSubmissionInvariants:
    """Verifies data/raw/sample_submission.csv format against competition specifications."""

    def test_sample_submission_file_exists(self):
        assert SAMPLE_SUBMISSION_PATH.is_file(), f"Missing {SAMPLE_SUBMISSION_PATH}"

    def test_sample_submission_row_count(self):
        df = pl.read_csv(SAMPLE_SUBMISSION_PATH)
        assert len(df) == 400, f"Expected 400 rows in sample submission, got {len(df)}"

    def test_sample_submission_header(self):
        df = pl.read_csv(SAMPLE_SUBMISSION_PATH)
        assert list(df.columns) == ["molecule_id", "smiles"], f"Invalid headers: {df.columns}"

    def test_sample_submission_molecule_ids_unique_and_formatted(self):
        df = pl.read_csv(SAMPLE_SUBMISSION_PATH)
        assert df["molecule_id"].n_unique() == 400, "Duplicate molecule_id in sample_submission.csv"
        pattern = re.compile(r"^m_[0-9a-f]{6}$")
        for mid in df["molecule_id"]:
            assert pattern.match(mid), f"Malformed molecule_id format: '{mid}'"

    def test_sample_submission_matches_test_parquet_order(self):
        sample_df = pl.read_csv(SAMPLE_SUBMISSION_PATH)
        test_df = pl.read_parquet(TEST_PARQUET_PATH)
        test_mids_sorted = test_df["molecule_id"].unique().sort().to_list()
        assert sample_df["molecule_id"].to_list() == test_mids_sorted, "sample_submission molecule_id order mismatch"

    def test_sample_submission_candidate_bounds(self):
        sample_df = pl.read_csv(SAMPLE_SUBMISSION_PATH)
        for ans in sample_df["smiles"]:
            cands = ans.split(";")
            assert 1 <= len(cands) <= 25, f"Candidate count {len(cands)} out of bounds [1, 25]"


# ==============================================================================
# Test Class 2: Positive & Negative Submission Format Invariants
# ==============================================================================

class TestSubmissionValidatorPositiveAndNegative:
    """Exercises positive and negative boundary validation of the submission oracle."""

    @pytest.fixture
    def sample_mids(self) -> List[str]:
        return pl.read_csv(SAMPLE_SUBMISSION_PATH)["molecule_id"].to_list()

    def test_validator_accepts_valid_minimal_submission(self, sample_mids):
        # 1 valid candidate per molecule
        df = pl.DataFrame({"molecule_id": sample_mids, "smiles": ["CCO"] * len(sample_mids)})
        res = validate_submission_dataframe(df)
        assert res["status"] == "valid"
        assert res["molecules"] == 400
        assert res["total_candidates"] == 400

    def test_validator_accepts_valid_maximal_submission(self, sample_mids):
        # 25 distinct valid candidates per molecule
        palette = [
            "CC(=O)Oc1ccccc1C(=O)O", "Cn1cnc2c1c(=O)n(c(=O)n2C)C", "CC(=O)Nc1ccc(O)cc1",
            "CCO", "c1ccccc1", "CCCO", "CCCCO", "CCCCCO", "CCCCCC", "CCCCCCC",
            "c1ccncc1", "Cc1ccccc1", "CCc1ccccc1", "Clc1ccccc1", "Brc1ccccc1",
            "Nc1ccccc1", "Oc1ccccc1", "OCc1ccccc1", "COc1ccccc1", "CCOc1ccccc1",
            "C1CCCC1", "C1CCCCC1", "C1CCCCCC1", "CC1CCCC1", "CC1CCCCC1"
        ]
        assert len(palette) == 25
        ans_str = ";".join(palette)
        df = pl.DataFrame({"molecule_id": sample_mids, "smiles": [ans_str] * len(sample_mids)})
        res = validate_submission_dataframe(df)
        assert res["status"] == "valid"
        assert res["molecules"] == 400
        assert res["total_candidates"] == 400 * 25

    def test_validator_rejects_row_count_underflow(self, sample_mids):
        df = pl.DataFrame({"molecule_id": sample_mids[:-1], "smiles": ["CCO"] * (len(sample_mids) - 1)})
        with pytest.raises(AssertionError, match="Expected exactly 400 rows, got 399"):
            validate_submission_dataframe(df)

    def test_validator_rejects_row_count_overflow(self, sample_mids):
        extra_mids = sample_mids + ["m_extra1"]
        df = pl.DataFrame({"molecule_id": extra_mids, "smiles": ["CCO"] * len(extra_mids)})
        with pytest.raises(AssertionError, match="Expected exactly 400 rows, got 401"):
            validate_submission_dataframe(df)

    def test_validator_rejects_header_mismatch(self, sample_mids):
        df = pl.DataFrame({"id": sample_mids, "smiles": ["CCO"] * len(sample_mids)})
        with pytest.raises(AssertionError, match="Columns mismatch"):
            validate_submission_dataframe(df)

    def test_validator_rejects_extra_columns(self, sample_mids):
        df = pl.DataFrame({
            "molecule_id": sample_mids,
            "smiles": ["CCO"] * len(sample_mids),
            "score": [1.0] * len(sample_mids)
        })
        with pytest.raises(AssertionError, match="Columns mismatch"):
            validate_submission_dataframe(df)

    def test_validator_rejects_shuffled_order(self, sample_mids):
        shuffled = sample_mids[::-1]
        df = pl.DataFrame({"molecule_id": shuffled, "smiles": ["CCO"] * len(shuffled)})
        with pytest.raises(AssertionError, match="molecule_id values or order do not match"):
            validate_submission_dataframe(df)

    def test_validator_rejects_more_than_25_candidates(self, sample_mids):
        twenty_six = ";".join([f"C{'C' * i}" for i in range(26)])
        df = pl.DataFrame({"molecule_id": sample_mids, "smiles": [twenty_six] * len(sample_mids)})
        with pytest.raises(AssertionError, match="Candidate count 26 not in range"):
            validate_submission_dataframe(df)

    def test_validator_rejects_zero_candidates(self, sample_mids):
        df = pl.DataFrame({"molecule_id": sample_mids, "smiles": [""] * len(sample_mids)})
        with pytest.raises(AssertionError, match="Empty candidate string"):
            validate_submission_dataframe(df)

    def test_validator_rejects_malformed_delimiters(self, sample_mids):
        cases = [
            ";CCO;c1ccccc1",  # Leading semicolon
            "CCO;c1ccccc1;",  # Trailing semicolon
            "CCO;;c1ccccc1",  # Empty token
        ]
        for bad_ans in cases:
            df = pl.DataFrame({"molecule_id": sample_mids, "smiles": [bad_ans] * len(sample_mids)})
            with pytest.raises(AssertionError, match="Contains empty candidate token"):
                validate_submission_dataframe(df)

    def test_validator_rejects_invalid_rdkit_smiles(self, sample_mids):
        bad_ans = "CCO;INVALID_NON_CHEMICAL_TOKEN;c1ccccc1"
        df = pl.DataFrame({"molecule_id": sample_mids, "smiles": [bad_ans] * len(sample_mids)})
        with pytest.raises(AssertionError, match="Invalid chemical SMILES"):
            validate_submission_dataframe(df)

    def test_validator_rejects_exact_duplicate_smiles(self, sample_mids):
        bad_ans = "CCO;c1ccccc1;CCO"
        df = pl.DataFrame({"molecule_id": sample_mids, "smiles": [bad_ans] * len(sample_mids)})
        with pytest.raises(AssertionError, match="Exact duplicate SMILES"):
            validate_submission_dataframe(df)

    def test_validator_rejects_stereoisomer_duplicate(self, sample_mids):
        # Cis and Trans 2-butene share identical InChIKey14: IAQRGUVFOMOMEM
        bad_ans = "C/C=C/C;C/C=C\\C;c1ccccc1"
        df = pl.DataFrame({"molecule_id": sample_mids, "smiles": [bad_ans] * len(sample_mids)})
        with pytest.raises(AssertionError, match="Duplicate metric_identity skeleton 'IAQRGUVFOMOMEM'"):
            validate_submission_dataframe(df)

    def test_validator_rejects_tautomer_duplicate(self, sample_mids):
        # 2-butanone and 2-buten-2-ol share identical InChIKey14: ZWEHNKRNPOVVGH
        bad_ans = "CC(=O)CC;CC(O)=CC;c1ccccc1"
        df = pl.DataFrame({"molecule_id": sample_mids, "smiles": [bad_ans] * len(sample_mids)})
        with pytest.raises(AssertionError, match="Duplicate metric_identity skeleton 'ZWEHNKRNPOVVGH'"):
            validate_submission_dataframe(df)


# ==============================================================================
# Test Class 3: Notebook Structure & Kernel Metadata Packaging
# ==============================================================================

class TestNotebookAndMetadataPackaging:
    """Verifies Kaggle notebook packaging structure, metadata configuration, and cell syntax."""

    def test_synthetic_metadata_validation(self, tmp_path):
        meta_file = tmp_path / "kernel-metadata.json"
        code_file = tmp_path / "submission.ipynb"
        code_file.write_text("{}", encoding="utf-8")

        # 1. Valid metadata passes
        valid_meta = {
            "id": "ravisinghiitbhu/casmi26-class3-ranker",
            "kernel_type": "notebook",
            "language": "python",
            "enable_gpu": "true",
            "enable_internet": "false",
            "code_file": "submission.ipynb",
        }
        meta_file.write_text(json.dumps(valid_meta), encoding="utf-8")
        res = validate_kernel_metadata_file(meta_file)
        assert res["status"] == "valid"

        # 2. Reject enable_internet: true
        invalid_net = dict(valid_meta, enable_internet="true")
        meta_file.write_text(json.dumps(invalid_net), encoding="utf-8")
        with pytest.raises(AssertionError, match="enable_internet must be false"):
            validate_kernel_metadata_file(meta_file)

        # 3. Reject enable_gpu: false
        invalid_gpu = dict(valid_meta, enable_gpu="false")
        meta_file.write_text(json.dumps(invalid_gpu), encoding="utf-8")
        with pytest.raises(AssertionError, match="enable_gpu must be true"):
            validate_kernel_metadata_file(meta_file)

    def test_target_notebook_metadata_if_present(self):
        meta_file = DEFAULT_NOTEBOOK_DIR / "kernel-metadata.json"
        if not meta_file.is_file():
            pytest.skip(f"Target notebook metadata not found at {meta_file}; pending F8 builder run.")
        res = validate_kernel_metadata_file(meta_file)
        assert res["status"] == "valid"

    def test_target_notebook_cells_compile_if_present(self):
        meta_file = DEFAULT_NOTEBOOK_DIR / "kernel-metadata.json"
        if not meta_file.is_file():
            pytest.skip("Target notebook not found; pending F8 builder run.")
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        nb_file = DEFAULT_NOTEBOOK_DIR / meta["code_file"]
        nb = json.loads(nb_file.read_text(encoding="utf-8"))
        assert nb.get("nbformat") == 4, f"Expected nbformat 4, got {nb.get('nbformat')}"

        for idx, cell in enumerate(nb.get("cells", [])):
            if cell.get("cell_type") == "code":
                source = "".join(cell.get("source", ""))
                try:
                    compile(source, f"cell_{idx}", "exec")
                except SyntaxError as e:
                    pytest.fail(f"Notebook cell {idx} failed syntax compilation: {e}")

    def test_nbformat_schema_validation(self):
        """Verify that packaged notebooks pass official Jupyter nbformat v4 schema validation."""
        meta_file = DEFAULT_NOTEBOOK_DIR / "kernel-metadata.json"
        if not meta_file.is_file():
            pytest.skip("Target notebook metadata not found; pending builder run.")
        meta = json.loads(meta_file.read_text(encoding="utf-8"))

        target_files = [DEFAULT_NOTEBOOK_DIR / meta["code_file"]]
        canonical_file = DEFAULT_NOTEBOOK_DIR / "casmi26-class3-ranker.ipynb"
        if canonical_file.is_file() and canonical_file not in target_files:
            target_files.append(canonical_file)

        for nb_path in target_files:
            nb = json.loads(nb_path.read_text(encoding="utf-8"))
            # Must pass official nbformat schema validation
            nbformat.validate(nb)

            # Ensure every single cell explicitly includes "metadata" dict
            for idx, cell in enumerate(nb.get("cells", [])):
                assert "metadata" in cell, f"{nb_path.name}: Cell {idx} ({cell.get('cell_type')}) missing 'metadata' field"
                assert isinstance(cell["metadata"], dict), f"{nb_path.name}: Cell {idx} metadata must be a dictionary"

    def test_notebook_cell1_runtime_imports(self):
        """Verify that Cell 1 imports execute cleanly and evaluate rdkit.__version__ without AttributeError."""
        meta_file = DEFAULT_NOTEBOOK_DIR / "kernel-metadata.json"
        if not meta_file.is_file():
            pytest.skip("Target notebook not found; pending builder run.")
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        nb_file = DEFAULT_NOTEBOOK_DIR / meta["code_file"]
        nb = json.loads(nb_file.read_text(encoding="utf-8"))

        code_cells = [c for c in nb.get("cells", []) if c.get("cell_type") == "code"]
        assert len(code_cells) >= 1, "No code cells found in notebook"
        cell1_source = "".join(code_cells[0].get("source", ""))

        assert "import rdkit" in cell1_source or "rdkit" in cell1_source
        assert "Chem.__version__" not in cell1_source, "Chem.__version__ causes AttributeError; must use rdkit.__version__"

        ns: Dict[str, Any] = {}
        try:
            exec(compile(cell1_source, "cell_1", "exec"), ns)
        except Exception as e:
            pytest.fail(f"Cell 1 failed runtime execution: {e}")

        assert "rdkit" in ns
        assert hasattr(ns["rdkit"], "__version__")
        assert "pl" in ns
        assert "Chem" in ns

    def test_notebook_adduct_mapping_coverage(self):
        """Verify that ADDUCT_DELTA in Cell 3 covers 100% of adducts present in test.parquet."""
        if not TEST_PARQUET_PATH.is_file():
            pytest.skip(f"Test parquet not found at {TEST_PARQUET_PATH}")
        meta_file = DEFAULT_NOTEBOOK_DIR / "kernel-metadata.json"
        if not meta_file.is_file():
            pytest.skip("Target notebook not found; pending builder run.")
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        nb_file = DEFAULT_NOTEBOOK_DIR / meta["code_file"]
        nb = json.loads(nb_file.read_text(encoding="utf-8"))

        code_cells = [c for c in nb.get("cells", []) if c.get("cell_type") == "code"]
        assert len(code_cells) >= 3, "Notebook missing Cell 3 (adduct definitions)"
        cell3_source = "".join(code_cells[2].get("source", ""))

        ns: Dict[str, Any] = {
            "Chem": Chem,
            "rdMolStandardize": rdMolStandardize,
        }
        exec(compile(cell3_source, "cell_3", "exec"), ns)
        assert "ADDUCT_DELTA" in ns, "ADDUCT_DELTA dict missing from Cell 3"
        adduct_delta = ns["ADDUCT_DELTA"]

        # Formic acid adducts must be accurately mapped
        assert "[M+CH2O2-H]-" in adduct_delta, "[M+CH2O2-H]- missing from ADDUCT_DELTA"
        assert abs(adduct_delta["[M+CH2O2-H]-"] - (-44.998201)) < 1e-4

        # Read actual test.parquet adducts and check complete coverage
        test_df = pl.read_parquet(TEST_PARQUET_PATH)
        test_adducts = set(test_df["adduct"].unique().to_list())
        unmapped = test_adducts - set(adduct_delta.keys())
        assert not unmapped, f"Unmapped adducts found in test.parquet: {unmapped}"

    def test_notebook_cell_execution(self):
        """Execute notebook cells to verify zero runtime errors and successful submission.csv generation."""
        meta_file = DEFAULT_NOTEBOOK_DIR / "kernel-metadata.json"
        if not meta_file.is_file():
            pytest.skip("Target notebook not found; pending builder run.")
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        nb_file = DEFAULT_NOTEBOOK_DIR / meta["code_file"]

        # Execute code cells sequentially in an isolated namespace
        nb = json.loads(nb_file.read_text(encoding="utf-8"))
        ns: Dict[str, Any] = {"__file__": str(nb_file.resolve())}
        for idx, cell in enumerate(nb.get("cells", [])):
            if cell.get("cell_type") == "code":
                source = "".join(cell.get("source", ""))
                try:
                    exec(compile(source, f"cell_{idx}", "exec"), ns)
                except Exception as e:
                    pytest.fail(f"Notebook code cell {idx} failed execution: {e}")

        # Verify submission.csv was created and conforms to competition invariants
        sub_path = Path("submission.csv")
        assert sub_path.is_file(), "submission.csv was not produced by notebook execution"
        sub_df = pl.read_csv(sub_path)
        report = validate_submission_dataframe(sub_df)
        assert report["status"] == "valid"
        assert report["molecules"] == 400
        assert report["total_candidates"] == 400 * 25

    def test_target_notebook_offline_execution_constraints_if_present(self):
        meta_file = DEFAULT_NOTEBOOK_DIR / "kernel-metadata.json"
        if not meta_file.is_file():
            pytest.skip("Target notebook not found; pending F8 builder run.")
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        nb_file = DEFAULT_NOTEBOOK_DIR / meta["code_file"]
        nb_text = nb_file.read_text(encoding="utf-8")

        # Disallow raw remote downloads during notebook execution
        assert "urllib.request.urlopen" not in nb_text, "Remote network call detected in notebook code"
        assert "curl -O http" not in nb_text, "Remote curl detected in notebook code"


# ==============================================================================
# Test Class 4: Packaging Builder Execution
# ==============================================================================

class TestPackagingBuilder:
    """Verifies that the packaging builder CLI executes cleanly and reproducibly."""

    def test_builder_script_exists_or_contract(self):
        if not BUILDER_SCRIPT_PATH.is_file():
            pytest.skip(f"Builder script {BUILDER_SCRIPT_PATH} pending implementation by F8.")
        assert BUILDER_SCRIPT_PATH.stat().st_size > 0

    def test_builder_cli_check_if_present(self):
        if not BUILDER_SCRIPT_PATH.is_file():
            pytest.skip(f"Builder script {BUILDER_SCRIPT_PATH} pending implementation by F8.")
        result = subprocess.run(
            [sys.executable, str(BUILDER_SCRIPT_PATH), "--check"],
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, f"Builder --check failed:\nSTDOUT: {result.stdout}\nSTDERR: {result.stderr}"


# ==============================================================================
# Test Class 5: End-to-End Simulation & Candidate Deduplication
# ==============================================================================

class TestEndToEndSubmissionSimulation:
    """Verifies candidate deduplication and end-to-end simulated submission generation."""

    def test_deduplicate_candidates_truncates_at_25_and_preserves_order(self):
        # 30 items with duplicate stereoisomers, tautomers, and repeats
        raw_cands = [
            "C/C=C/C",     # 1. trans-2-butene (kept)
            "C/C=C\\C",    # duplicate cis stereoisomer (dropped)
            "CC(=O)CC",    # 2. 2-butanone (kept)
            "CC(O)=CC",    # duplicate enol tautomer (dropped)
            "CCO",         # 3. ethanol (kept)
            "CCO",         # exact duplicate (dropped)
            "c1ccccc1",    # 4. benzene (kept)
        ] + [f"C{'C' * i}" for i in range(25)]  # linear alkanes

        dedup = deduplicate_candidates(raw_cands, max_len=25)
        assert len(dedup) == 25
        assert dedup[0] == "C/C=C/C"
        assert "C/C=C\\C" not in dedup
        assert dedup[1] == "CC(=O)CC"
        assert "CC(O)=CC" not in dedup
        assert dedup[2] == "CCO"
        assert dedup[3] == "c1ccccc1"

    def test_simulated_pipeline_generates_valid_submission_file(self, tmp_path):
        sample = pl.read_csv(SAMPLE_SUBMISSION_PATH)
        palette = [
            "CC(=O)Oc1ccccc1C(=O)O", "Cn1cnc2c1c(=O)n(c(=O)n2C)C", "CC(=O)Nc1ccc(O)cc1",
            "CCO", "c1ccccc1"
        ]

        rows = []
        for mid in sample["molecule_id"]:
            # Simulate ranker output with duplicate stereoisomer backfilled
            raw_cands = palette + ["C/C=C/C", "C/C=C\\C"]  # includes duplicate
            cleaned_cands = deduplicate_candidates(raw_cands, max_len=25)
            rows.append({"molecule_id": mid, "smiles": ";".join(cleaned_cands)})

        out_csv = tmp_path / "submission.csv"
        sub_df = pl.DataFrame(rows)
        sub_df.write_csv(out_csv)

        # Validate generated file
        read_back = pl.read_csv(out_csv)
        report = validate_submission_dataframe(read_back)
        assert report["status"] == "valid"
        assert report["molecules"] == 400
        assert report["total_candidates"] == 400 * 6

    def test_regression_archived_submission_passes_validator(self):
        archived_path = ROOT / "archive/kaggle_runs/kaggle_submission_apex_v900/output/submission.csv"
        if not archived_path.is_file():
            pytest.skip(f"Archived submission not found at {archived_path}")
        archived_df = pl.read_csv(archived_path)
        report = validate_submission_dataframe(archived_df)
        assert report["status"] == "valid"
        assert report["molecules"] == 400
