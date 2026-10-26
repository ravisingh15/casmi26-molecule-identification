"""Build casmi26-v43-neural015 and casmi26-v44-neural035 clean notebooks."""
import ast
import copy
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
AUDIT = ROOT / 'audits/2026-10-25-recovery'


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def code_hash(nb: dict) -> str:
    code_cells = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']
    return sha(json.dumps(code_cells, separators=(',', ':')).encode())


def main():
    source_folder = AUDIT / 'public_neural025'
    meta = json.loads((source_folder / 'kernel-metadata.json').read_text())
    source_path = source_folder / meta['code_file']
    base_neural = json.loads(source_path.read_text())

    print(f'Read base neural from {source_path}')

    # Verify base notebook structure
    assert 'NEURAL_WEIGHT = 0.15' in ''.join(base_neural['cells'][1]['source'])
    assert 'assert NEURAL_WEIGHT == 0.15' in ''.join(base_neural['cells'][9]['source'])

    experiments = [
        (0.15, 'casmi26-v43-neural015', 'Rank-1 Shielded Frontier (Strict Mathematical Rank-1 Preservation)'),
        (0.35, 'casmi26-v44-neural035', 'Rank-2 Contested Frontier (Bounded Neural Challenge, Rank 3+ Excluded)'),
    ]

    for target_weight, slug, subtitle in experiments:
        folder = ROOT / 'notebooks/archive/versions' / slug
        folder.mkdir(parents=True, exist_ok=True)

        nb = copy.deepcopy(base_neural)

        # 1. Update Cell 1 (code)
        s1 = ''.join(nb['cells'][1]['source'])
        s1 = s1.replace('NEURAL_WEIGHT = 0.15', f'NEURAL_WEIGHT = {target_weight}')
        s1 = s1.replace('NEURAL_WEIGHT == 0.15', f'NEURAL_WEIGHT == {target_weight}')
        nb['cells'][1]['source'] = [s1]

        # 2. Update Cell 9 (code)
        s9 = ''.join(nb['cells'][9]['source'])
        s9 = s9.replace('NEURAL_WEIGHT == 0.15', f'NEURAL_WEIGHT == {target_weight}')
        exp_tag = f'corrected_pubchem_fixed_neural_{int(target_weight * 100):03d}'
        s9 = s9.replace('corrected_pubchem_fixed_neural_015', exp_tag)
        nb['cells'][9]['source'] = [s9]

        # 3. Prepend markdown cell 0 with experiment overview
        header = [
            f'# {slug}: Neural Reranker with Weight {target_weight}\n',
            f'### {subtitle}\n\n',
            f'- **RRF Fusion**: `1 / (3 + rank_base) + {target_weight} / (3 + rank_neural)`\n',
            f'- **Base Pipeline**: Corrected PubChem Candidate Evidence (0.465 LB control)\n',
            f'- **Model Checkpoint**: `sanpier/casmi-spectrum-model-v1` (`final_model.pt`)\n',
            f'- **Candidate Integrity**: 100% candidate set preserved; only order within top 25 is refined.\n'
        ]
        nb['cells'].insert(0, {'cell_type': 'markdown', 'metadata': {}, 'source': header})

        # 4. Clear execution outputs and validate AST syntax
        for c in nb['cells']:
            if c['cell_type'] == 'code':
                c['outputs'] = []
                c['execution_count'] = None
                ast.parse(''.join(c['source']))

        # 5. Metadata
        nb_meta = copy.deepcopy(meta)
        nb_meta.pop('id_no', None)
        nb_meta.update(
            id=f'ravisinghiitbhu/{slug}',
            title=slug,
            code_file=f'{slug}.ipynb',
            is_private=True,
            enable_gpu=True,
            enable_internet=False,
        )
        nb_meta['dataset_sources'] = [s for s in nb_meta['dataset_sources'] if s]

        # 6. Save files
        code_file = folder / nb_meta['code_file']
        code_file.write_text(json.dumps(nb, indent=1) + '\n')
        (folder / 'kernel-metadata.json').write_text(json.dumps(nb_meta, indent=2) + '\n')

        manifest = {
            'source': str(source_path.relative_to(ROOT)),
            'source_sha256': sha(source_path.read_bytes()),
            'neural_weight': target_weight,
            'rrf_offset': 3.0,
            'experiment_tag': exp_tag,
            'notebook_sha256': sha(code_file.read_bytes()),
            'executable_source_sha256': code_hash(nb),
            'kernel': nb_meta['id']
        }
        (folder / 'build_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')

        print(f'[+] Successfully built {slug}:')
        print(f'    - Kernel ID: {nb_meta["id"]}')
        print(f'    - Notebook: {code_file.name} ({code_file.stat().st_size:,} bytes)')
        print(f'    - Notebook SHA256: {manifest["notebook_sha256"][:16]}...')
        print(f'    - Code Hash: {manifest["executable_source_sha256"][:16]}...')


if __name__ == '__main__':
    main()
