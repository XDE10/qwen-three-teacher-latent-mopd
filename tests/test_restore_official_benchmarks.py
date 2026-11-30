import gzip
import hashlib
import io

import pytest

from scripts import restore_official_benchmarks as restore


class FakeResponse(io.BytesIO):
    def __init__(self, data, content_length=None):
        super().__init__(data)
        self.headers = {} if content_length is None else {'Content-Length': str(content_length)}
        self.read_calls = 0

    def read(self, size=-1):
        self.read_calls += 1
        return super().read(size)

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.close()


def _configure_fixture(monkeypatch, tmp_path, payload, source_limit):
    target = tmp_path / 'output' / 'HumanEvalPlus-fixture.jsonl'
    meta = {
        'path': str(target),
        'sha256': hashlib.sha256(payload).hexdigest(),
        'rows': sum(1 for line in payload.splitlines() if line.strip()),
    }
    monkeypatch.setattr(restore, 'OFFICIAL_CODE', {'humanevalplus': meta})
    monkeypatch.setitem(restore.SIZES, 'humanevalplus', len(payload))
    monkeypatch.setitem(restore.SOURCE_SIZE_LIMITS, 'humanevalplus', source_limit)
    return target, meta


@pytest.mark.parametrize('compressed', [False, True])
def test_restore_accepts_bounded_raw_and_gzip_sources(tmp_path, monkeypatch, compressed):
    payload = b'{"task_id":"HumanEval/0"}\n{"task_id":"HumanEval/1"}\n'
    encoded = gzip.compress(payload) if compressed else payload
    target, meta = _configure_fixture(monkeypatch, tmp_path, payload, len(encoded))
    source_dir = tmp_path / 'sources'
    source_dir.mkdir()
    suffix = '.jsonl.gz' if compressed else '.jsonl'
    (source_dir / f'HumanEvalPlus-copy{suffix}').write_bytes(encoded)

    restore.restore_benchmark('humanevalplus', meta, source_dir)

    assert target.read_bytes() == payload
    assert not list(target.parent.glob(f'.{target.name}.*'))


def test_restore_rejects_expansion_before_replacing_target(tmp_path, monkeypatch):
    expected = b'{"task_id":"HumanEval/0"}\n'
    bomb = gzip.compress(expected + b'A' * 100_000)
    target, meta = _configure_fixture(monkeypatch, tmp_path, expected, len(bomb))
    target.parent.mkdir(parents=True)
    target.write_bytes(b'previous invalid copy')
    source_dir = tmp_path / 'sources'
    source_dir.mkdir()
    (source_dir / 'HumanEvalPlus-copy.jsonl.gz').write_bytes(bomb)

    with pytest.raises(ValueError, match='expanded data exceeds'):
        restore.restore_benchmark('humanevalplus', meta, source_dir)

    assert target.read_bytes() == b'previous invalid copy'
    assert not list(target.parent.glob(f'.{target.name}.*'))


def test_restore_rejects_oversized_local_source_before_decode(tmp_path, monkeypatch):
    expected = b'{"task_id":"HumanEval/0"}\n'
    target, meta = _configure_fixture(monkeypatch, tmp_path, expected, len(expected))
    source_dir = tmp_path / 'sources'
    source_dir.mkdir()
    (source_dir / 'HumanEvalPlus-copy.jsonl').write_bytes(b'x' * (len(expected) + 1))

    with pytest.raises(ValueError, match='source size'):
        restore.restore_benchmark('humanevalplus', meta, source_dir)

    assert not target.exists()
    assert not list(target.parent.glob(f'.{target.name}.*'))


def test_fetch_rejects_oversized_declared_or_streamed_response(tmp_path, monkeypatch):
    limit = 16
    declared = FakeResponse(b'not read', content_length=limit + 1)
    streamed = FakeResponse(b'x' * (limit + 1))
    responses = iter((declared, streamed))
    monkeypatch.setattr(restore.urllib.request, 'urlopen', lambda *_args, **_kwargs: next(responses))

    with pytest.raises(ValueError, match='Content-Length'):
        restore.fetch('https://example.invalid/declared', tmp_path / 'declared', limit, attempts=1)
    assert declared.read_calls == 0

    with pytest.raises(ValueError, match='source exceeds'):
        restore.fetch('https://example.invalid/streamed', tmp_path / 'streamed', limit, attempts=1)
    assert (tmp_path / 'streamed').stat().st_size <= limit
