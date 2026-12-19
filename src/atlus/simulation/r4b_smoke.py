"""Check optimizer recovery in a fresh process before the six-fit queue."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
import torch
from .r4b_data import Panel
from .r4b_train import Batch, Model, optimizer, step, save, restore


def check(p, device):
    torch.set_num_threads(1)
    fit = p.split(1)[0]
    largest = max(fit, key=lambda i: p.pairs[i]["nodes"])
    for kind in ("V", "G"):
        torch.manual_seed(71)
        batch = Batch(p, fit, kind, device)

        def create():
            model = Model(kind, p.common.shape[-1], p.change.shape[-1]).to(device)
            return model, optimizer(model)

        model, opt = create()
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            loss, _ = step(model, opt, batch, [largest])
            save(folder, model, opt, dict(signature=[kind], train=[loss]))
            step(model, opt, batch, fit[:1])
            (folder / "005-incomplete.pt").write_bytes(b"partial")
            resumed, new_opt = create()
            restore(folder, resumed, new_opt, [kind])
            step(resumed, new_opt, batch, fit[:1])
            model.eval()
            resumed.eval()
            with torch.no_grad():
                args = batch.inputs(fit[:1])
                errors = []
                for a, b in zip(model(*args), resumed(*args)):
                    errors.append((a - b).abs().max().item())
                    torch.testing.assert_close(a, b, atol=3e-5, rtol=1e-4)
        print(
            kind,
            sum(x.numel() for x in model.parameters()),
            "max output drift",
            max(errors),
            "peak CUDA bytes" if device == "cuda" else "CPU",
            torch.cuda.max_memory_allocated() if device == "cuda" else "",
            flush=True,
        )
        batch.arrays.cache_clear()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    check(Panel(args.root), args.device)
