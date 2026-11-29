"""Unit tests for derived continuation identities, approved-pool schedules, and boundaries.

Uses synthetic fixtures on CPU; requires no model downloads, private artifacts, or GPU.
"""
import copy
import json
from pathlib import Path
import tempfile
import unittest

from scripts import continue_latent_mopd_three as extension


def write_jsonl(path, rows):
    path.write_text(''.join(json.dumps(row) + '\n' for row in rows), encoding='utf-8')


def synthetic_release(root):
    pools = {
        d: [{'sample_id': f'{d}/synthetic/{i}', 'domain': d, 'training_approved': True} for i in range(1056)]
        for d in extension.DOMAINS
    }
    for domain, rows in pools.items():
        write_jsonl(root / f'{domain}_train.jsonl', rows)
    schedule = []
    for step in range(1, 63):
        domain = extension.DOMAINS[(step - 1) % 3]
        offset = ((step - 1) // 3) * 32
        schedule.append({
            'step': step,
            'domain': domain,
            'sample_ids': [r['sample_id'] for r in pools[domain][offset:offset + 32]],
        })
    write_jsonl(root / 'schedule.jsonl', schedule)
    (root / 'protected_ids.json').write_text(json.dumps({'sample_ids': ['protected-dev']}), encoding='utf-8')
    files = {p.name: {'sha256': extension.sha(p)} for p in root.iterdir()}
    manifest = root / 'manifest.json'
    manifest.write_text(json.dumps({
        'approval': {'approver': 'synthetic-test-fixture'},
        'files': files,
        'protected_dev_ids_file': 'protected_ids.json',
    }), encoding='utf-8')
    return manifest


class ContinuationTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.tmp = Path(temporary.name)
        self.parent = {
            'config': {
                'steps': 62,
                'output_dir': str((self.tmp / 'parent').resolve()),
                'seed': 42,
                'responses': 4,
                'max_new_tokens': 16384,
                'rollout_batch': 4,
                'teachers': {'math': 'fixed-math', 'code': 'fixed-code', 'logic': 'fixed-logic'},
                'data_manifest': 'frozen/manifest.json',
            },
            'source_files': {'trainer.py': 'fixed-trainer'},
            'generation': {'do_sample': True},
            'pinned_packages': {'torch': '2.8.0'},
            'manifest_sha': 'frozen',
            'audit_sha': 'audit',
            'tokenizer_files': {'tokenizer.json': 'fixed-tokenizer'},
        }
        self.output = (self.tmp / 'extension80' / 'latent_mopd_three_latent').resolve()
        self.child = copy.deepcopy(self.parent)
        self.child['config'].update(steps=80, output_dir=str(self.output))
        self.lineage = {'parent_step': 62, 'target_step': 80, 'entrypoint_sha256': 'entry'}
        self.manifest = synthetic_release(self.tmp / 'release') if False else synthetic_release(self.tmp)

    def test_explicit_budget_and_output_migration_leaves_parent_unchanged(self):
        snapshot = copy.deepcopy(self.parent)
        result = extension.derive_hard(self.parent, self.child, self.lineage, self.output)
        self.assertEqual(result['continuation'], self.lineage)
        self.assertEqual(self.parent, snapshot)
        self.assertEqual(result['source_files'], self.parent['source_files'])
        self.assertEqual(result['generation'], self.parent['generation'])
        result['config']['seed'] = 7
        self.assertEqual(self.child['config']['seed'], 42)

    def test_recipe_identity_changes_are_rejected(self):
        for field in ('seed', 'responses', 'max_new_tokens', 'rollout_batch', 'teachers', 'data_manifest'):
            with self.subTest(field=field):
                child = copy.deepcopy(self.child)
                child['config'][field] = 'changed'
                with self.assertRaises(ValueError):
                    extension.derive_hard(self.parent, child, self.lineage, self.output)
        for field in ('source_files', 'generation', 'pinned_packages', 'manifest_sha', 'audit_sha', 'tokenizer_files'):
            with self.subTest(field=field):
                child = copy.deepcopy(self.child)
                child[field] = 'changed'
                with self.assertRaises(ValueError):
                    extension.derive_hard(self.parent, child, self.lineage, self.output)

    def test_80_step_plan_preserves_62_and_uses_new_approved_rows(self):
        plan = extension.make_plan(self.manifest, target=80)
        self.assertEqual(plan[:62], extension.read_rows(self.manifest.with_name('schedule.jsonl')))
        self.assertEqual(len(plan), 80)
        before = {sample for step in plan[:62] for sample in step['sample_ids']}
        after = [sample for step in plan[62:] for sample in step['sample_ids']]
        self.assertEqual(len(before), 1984)
        self.assertEqual(len(after), 576)
        self.assertEqual(len(set(after)), 576)
        self.assertFalse(before.intersection(after))
        self.assertEqual([row['domain'] for row in plan[62:65]], ['logic', 'math', 'code'])
        for domain in extension.DOMAINS:
            self.assertEqual(sum(row['domain'] == domain for row in plan[62:]), 6)

    def test_next_stage_80_to_98_keeps_recipe_identity(self):
        parent80 = copy.deepcopy(self.child)
        parent80['continuation'] = {'schema': 'explicit-chain-continuation-1', 'parent_step': 62, 'target_step': 80}
        child98 = copy.deepcopy(parent80)
        child98.pop('continuation')
        child98['config']['steps'] = 98
        out = (self.tmp / 'extension98' / 'latent_mopd_three_latent').resolve()
        child98['config']['output_dir'] = str(out)
        lineage = {'schema': 'explicit-chain-continuation-1', 'parent_step': 80, 'target_step': 98}
        result = extension.derive_hard(parent80, child98, lineage, out, 98)
        self.assertEqual(result['continuation']['parent_step'], 80)
        self.assertEqual(result['generation'], self.parent['generation'])
        self.assertEqual(result['source_files'], self.parent['source_files'])
        self.assertEqual(parent80['config']['steps'], 80)

    def test_next_schedule_extends_80_without_repeating_rows(self):
        plan80 = extension.make_plan(self.manifest, 80)
        plan98 = extension.make_plan(self.manifest, 98)
        self.assertEqual(plan98[:80], plan80)
        before = {sample for row in plan80 for sample in row['sample_ids']}
        extra = [sample for row in plan98[80:] for sample in row['sample_ids']]
        self.assertEqual(len(extra), 576)
        self.assertFalse(before.intersection(extra))
        self.assertEqual(plan98[80]['domain'], 'logic')

    def test_fixed_save_boundaries(self):
        self.assertEqual(list(extension.segment_stops(62, 80, 5)), [65, 70, 75, 80])
        self.assertEqual(list(extension.segment_stops(62, 71, 5)), [65, 70, 71])
        self.assertEqual(list(extension.segment_stops(80, 98, 5)), [85, 90, 95, 98])
        with self.assertRaises(ValueError):
            list(extension.segment_stops(80, 98, 0))
