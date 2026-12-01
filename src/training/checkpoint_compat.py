"""Source digests reviewed for checkpoint-format-only compatibility."""

_FILES = ('src/training/opd_v3.py', 'src/training/runtime_v3.py', 'src/training/latent_mopd_three.py')

# 2077ed7 predates the engine schema, 12a6aa3 already writes it. Both use
# the same training recipe. Pin the receiving source bytes too, so subsequent
# trainer changes cannot silently inherit this compatibility exception.
LEGACY_SOURCES = (
    ('f645b829a9bb81f4358ff1543f145aa45709c32b5a2ac3acc2355b104e5ca140',
     '4f8b0d02f4bbcf9b8572507f63bc5daed95d2a5678c8b5b92310e5323eb333f4',
     'c7c3a323ce188bc2d87af85ff030035033b18574a621fbc987c93489463cb72b'),
    ('fcc50c2d03db41cbc47433ceb03f01182c0da47f4ef3532b9a303748d8ab2646',
     '4f8b0d02f4bbcf9b8572507f63bc5daed95d2a5678c8b5b92310e5323eb333f4',
     'fff58c697e382cbd3df69ed732ab5e44b9ccc37ace64352906688ce508000f96'),
)
CURRENT_SOURCES = ('c624f5a07aba1bc1b68cc7d18db7988db02005e862c7a3f4a4074a1e0ac894c9',
                   'e5690f0b951e18296ca7199620dfd2294794842edf235aa0819fdfc763a6b8e1',
                   'ccd127716c9da8b4814a88494cff23299ca23d4979690a12f0b5ec4cf3c1ce25')
_LEGACY_ENTRYPOINT = '5ee6fd90a20e6487d01d9b1f4b6c8157b9d8aaaa105bc46922476853004c568c'
_CURRENT_ENTRYPOINT = 'f09d5dbfb85a61e88199d9b312b019522f77d06bdd487c1a51f748dd5bb7c207'


def compatible_checkpoint_sources(saved, current):
    if not isinstance(saved, dict) or not isinstance(current, dict) or saved.keys() != current.keys():
        return False
    if not set(_FILES[:2]) <= saved.keys():
        return False
    if any(saved[path] != digest for path, digest in current.items() if path not in _FILES):
        return False
    positions = [index for index, path in enumerate(_FILES) if path in current]
    return (all(current[_FILES[i]] == CURRENT_SOURCES[i] for i in positions)
            and any(all(saved[_FILES[i]] == source[i] for i in positions) for source in LEGACY_SOURCES))


def compatible_checkpoint_lineage(saved, current):
    if not isinstance(saved, dict) or not isinstance(current, dict):
        return False
    return (saved.get('entrypoint_sha256') == _LEGACY_ENTRYPOINT
            and current.get('entrypoint_sha256') == _CURRENT_ENTRYPOINT
            and {**saved, 'entrypoint_sha256': _CURRENT_ENTRYPOINT} == current)
