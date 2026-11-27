"""Check the archived payload and CPU JIT against its strict PyTorch checkpoint."""
import hashlib
import json
from pathlib import Path

import torch
from himloco_lab.utils.checkpoint import load_inference_model


def main():
    root = Path(__file__).resolve().parent
    manifest = json.loads((root / 'manifest.json').read_text())
    for name, expected in manifest['sha256'].items():
        actual = hashlib.sha256((root / name).read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f'Archive SHA256 mismatch: {name}')
    state = torch.load(root / 'model_7500.pt', weights_only=True, map_location='cpu')
    assert state['iter'] == 7500 and state['tot_timesteps'] == 3072000000
    assert state['training_curriculum']['schedule']['progress'] == 0.
    assert 'optimizer_state_dict' in state and 'estimator_optimizer_state_dict' in state
    model, _ = load_inference_model(root / 'model_7500.pt')
    jit = torch.jit.load(str(root / 'policy.pt'), map_location='cpu').eval()
    with torch.random.fork_rng(devices=[]), torch.inference_mode():
        torch.manual_seed(37)
        for count in (1, 17, 64):
            observation = torch.randn(count, 270)
            action = jit(observation)
            assert action.shape == (count, 12) and action.isfinite().all()
            torch.testing.assert_close(action, model.act_inference(observation), atol=1.e-6, rtol=1.e-6)
    print('STANDING_V1_ARCHIVE_OK: hashes, complete checkpoint, strict load, CPU JIT batches 1/17/64')


if __name__ == '__main__':
    main()
