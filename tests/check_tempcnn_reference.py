"""One-off check of the TempCNN block against the PyTorch implementation of Pelletier et al. (2019) in BreizhCrops.

BreizhCrops code is not part of this repository. Download breizhcrops 0.0.4.1 from PyPI
(pip download breizhcrops==0.0.4.1 --no-deps), extract the wheel and pass the path of
breizhcrops/models/TempCNN.py:

    python tests/check_tempcnn_reference.py /path/to/breizhcrops/models/TempCNN.py

The block of src/models.py and the block of BreizhCrops must have the same parameters and give the same output when
the weights are copied, in training and in evaluation mode.
"""
import importlib.util
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import models  # noqa: E402


def load_reference(path):
    spec = importlib.util.spec_from_file_location("breizhcrops_tempcnn", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Conv1D_BatchNorm_Relu_Dropout


def main(path):
    reference_block = load_reference(path)
    rows = []
    for kernel in (5, 7, 9, 11):
        torch.manual_seed(0)
        reference = reference_block(17, 64, kernel_size=kernel, drop_probability=0.0)
        own = models.TempCNNBlock(17, 64, kernel, dropout=0.0)
        own.load_state_dict({k.replace("block.", ""): v for k, v in reference.state_dict().items()})
        n_ref = sum(p.numel() for p in reference.parameters())
        n_own = sum(p.numel() for p in own.parameters())
        x = torch.randn(8, 17, 120)
        same_train = torch.allclose(reference.train()(x), own.train()(x), atol=1e-6)
        same_eval = torch.allclose(reference.eval()(x), own.eval()(x), atol=1e-6)
        rows.append((kernel, n_ref, n_own, same_train, same_eval))
    print("kernel  parameters (BreizhCrops / own)  same output (train / eval)")
    for kernel, n_ref, n_own, same_train, same_eval in rows:
        print(f"{kernel:>6}  {n_ref:>10} / {n_own:<10}            {same_train} / {same_eval}")
    if not all(r[1] == r[2] and r[3] and r[4] for r in rows):
        raise SystemExit("TempCNN block differs from the BreizhCrops block")


if __name__ == "__main__":
    main(sys.argv[1])
