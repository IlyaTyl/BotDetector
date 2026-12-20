import hashlib
import json

import pytest

from src.config import RUBERT_MODEL_NAME
from src.rubert_artifacts import artifact_signature, read_manifest, verify_artifacts


@pytest.fixture
def artifact(tmp_path):
    hashes = {}
    for name in ('config.json', 'tokenizer_config.json', 'tokenizer.json', 'model.safetensors'):
        data = name.encode()
        (tmp_path/name).write_bytes(data)
        hashes[name] = hashlib.sha256(data).hexdigest()
    manifest = {'metadata': {'model_name': RUBERT_MODEL_NAME, 'settings': {'max_length': 64}}, 'model_hashes': hashes}
    (tmp_path/'training_metadata.json').write_text(json.dumps(manifest), encoding='utf-8')
    return tmp_path

def test_valid_manifest(artifact):
    assert verify_artifacts(artifact)['metadata']['settings']['max_length'] == 64
    assert len(artifact_signature(artifact)) == 5

def test_changed_weights(artifact):
    signature = artifact_signature(artifact)
    (artifact/'model.safetensors').write_bytes(b'changed')
    assert signature != artifact_signature(artifact)
    with pytest.raises(ValueError, match='Контрольная сумма'):
        verify_artifacts(artifact)

def test_missing_file(artifact):
    (artifact/'tokenizer.json').unlink()
    with pytest.raises(FileNotFoundError):
        verify_artifacts(artifact)

def test_invalid_manifest(artifact):
    path = artifact/'training_metadata.json'
    data = read_manifest(artifact)
    data['metadata']['settings']['max_length'] = 999
    path.write_text(json.dumps(data), encoding='utf-8')
    with pytest.raises(ValueError):
        read_manifest(artifact)
