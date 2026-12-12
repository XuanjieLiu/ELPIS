"""Train the released dots_elpis model on the 68 parity-control examples in Appendix A.11.

python paper/train_parity.py RUN_DIR --seed 2027
For timing only, add --warmup 20 --benchmark-steps 120. Each seed uses a
separate directory. --resume restarts from the most recent 2,000-epoch snapshot.
No evaluation pairs are passed to the trainer. The released optimizer update,
full-batch shuffle, objective, training-loss averaging/rounding and checkpoint
selection are retained. Held-out monitoring and training image plots are omitted.
"""
import argparse
from contextlib import redirect_stdout
import csv
import hashlib
import json
import os
from pathlib import Path
import random
import runpy
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch


LOSS_NAMES = ["loss_ED", "VQ_C", "plus_recon", "plus_z", "loss_oper",
              "content_loss", "style_loss", "sample_loss", "fragment_loss"]


def atomic_json(path, obj):
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(obj, indent=2) + "\n")
    temp.replace(path)


def atomic_save(path, obj):
    temp = path.with_suffix(".pt.tmp")
    torch.save(obj, temp)
    temp.replace(path)


def make_train_folder(vision, folder, observed):
    base = vision / "dataset/single_style_pairs(0,20)_tripleSet"
    paths = {}
    for part in ("train", "test_1", "test_2"):
        for triple in (base / part).iterdir():
            key = tuple(map(int, triple.name.split("-")[:2]))
            if key in observed:
                assert key not in paths
                paths[key] = triple
    assert len(paths) == len(observed) == 68
    for (a, b), k in sorted(observed.items()):
        src = paths[a, b]
        expected = {f"a-{a}.png", f"b-{b}.png", f"c-{k}.png"}
        assert {p.name for p in src.iterdir()} == expected
        (folder / src.name).symlink_to(src, target_is_directory=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--benchmark-steps", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.benchmark_steps < 0 or args.warmup < 1:
        parser.error("Choose a positive warmup and a nonnegative measurement length.")
    if not torch.cuda.is_available():
        raise RuntimeError("Start on a compute node with a CUDA GPU.")
    analysis = Path(__file__).resolve().parent
    vision, out = analysis.parent / "vision", args.out.resolve()
    sys.path[:0] = [str(vision/"VQ"), str(vision), str(analysis)]
    from train import PlusTrainer
    from visual_imgs import VisImgs
    from loss_counter import LossCounter, find_optimal_checkpoint, read_record
    from parity import comparison_splits

    _, _, observed = comparison_splits()
    cfg_file = vision / "VQ/exp/dots_elpis/train_config.py"
    config = runpy.run_path(str(cfg_file))["CONFIG"]
    assert config["num_epochs"] == 50001 and config["log_interval"] == 500
    assert config["batch_size"] == 128 and config["checkpoint_interval"] == 2000
    assert config["is_full_symm"] and not config["is_assoc"]
    selection = config["eval_config"]["optimal_checkpoint_finding_config"]
    count = config["num_epochs"] // config["checkpoint_interval"]
    candidates = [i * config["checkpoint_interval"]
                  for i in range(int(selection["iter_after"] * count), count)]
    assert candidates == list(range(4000, 48001, 2000))
    args.out.mkdir(parents=True, exist_ok=True)
    resume_file = out / "restart.pt"
    if args.resume:
        if args.benchmark_steps or not resume_file.exists() or (out/"complete.json").exists():
            raise ValueError("No incomplete full run available to resume.")
    elif any(out.iterdir()):
        raise ValueError(f"Choose a new output directory: {out}")

    # Preserve the released PyTorch precision and optimizer defaults. Setting
    # seeds fixes initialization, shuffles and the sampled compositional paths.
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    protocol = dict(seed=args.seed,
                    train_pairs=[[a, b, t] for (a, b), t in sorted(observed.items())],
                    config_sha256=hashlib.sha256(cfg_file.read_bytes()).hexdigest(),
                    train_sha256=hashlib.sha256((vision/"VQ/train.py").read_bytes()).hexdigest(),
                    model_sha256=hashlib.sha256((vision/"VQ/VQVAE.py").read_bytes()).hexdigest(),
                    candidates=candidates, keys=selection["keys"])
    if args.resume:
        if json.loads((out/"protocol.json").read_text()) != protocol:
            raise ValueError("Resume configuration differs from the training snapshot.")
    else:
        atomic_json(out/"protocol.json", protocol)
        atomic_json(out/"hardware.json", dict(
                    gpu=torch.cuda.get_device_name(0), pytorch=str(torch.__version__),
                    cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                    cudnn_tf32=torch.backends.cudnn.allow_tf32,
                    matmul_precision=torch.get_float32_matmul_precision()))

    with TemporaryDirectory(prefix="elpis-parity-") as temp, open(os.devnull, "w") as quiet:
        make_train_folder(vision, Path(temp), observed)
        config.update(train_data_path=temp, use_eval_set=False, plus_eval_set_path=None,
                      single_img_eval_set_path=None, is_save_img=False)
        trainer = PlusTrainer(config)
        assert len(trainer.train_loader) == 1 and len(trainer.train_loader.dataset) == 68
        assert trainer.plus_eval_loader is None and trainer.single_img_eval_loader is None
        trainer.model.train()
        optim = torch.optim.Adam(trainer.model.parameters(), lr=trainer.learning_rate)
        counter = LossCounter(LOSS_NAMES, str(out/"Train_record.txt"))
        start = 0
        if args.resume:
            state = torch.load(resume_file, map_location="cpu", weights_only=False)
            trainer.model.load_state_dict(state["model"])
            optim.load_state_dict(state["optimizer"])
            random.setstate(state["python_rng"])
            torch.set_rng_state(state["cpu_rng"])
            torch.cuda.set_rng_state(state["gpu_rng"])
            start = state["epoch"] + 1
            # Drop any logs written between the committed snapshot and interruption.
            lines = (out/"Train_record.txt").read_text().splitlines(True)
            (out/"Train_record.txt").write_text("".join(line for line in lines
                    if int(line.split("-", 1)[0]) < start))
            del state
        steps = args.warmup + args.benchmark_steps if args.benchmark_steps else trainer.num_epochs
        timer = perf_counter()
        for epoch in range(start, steps):
            if args.benchmark_steps and epoch == args.warmup:
                torch.cuda.synchronize()
                timer = perf_counter()
            # Direct call to the released training update, including both active
            # identities, all intermediate VQ costs, backward, and Adam.step().
            with redirect_stdout(quiet):
                trainer.one_epoch(epoch, counter, trainer.train_loader, False, VisImgs(), optim)
            if not epoch % trainer.log_interval:
                row = counter.make_record(epoch)
                if not all(np.isfinite(float(field.split(":")[1]))
                           for field in row.split("-", 1)[1].strip().split(",")):
                    raise FloatingPointError(f"Nonfinite training loss at epoch {epoch}")
                with (out/"Train_record.txt").open("a") as fp:
                    fp.write(row)
                counter.clear_values_list()
            if not args.benchmark_steps and epoch in candidates:
                atomic_save(out/f"checkpoint_{epoch}.pt", trainer.model.state_dict())
            if not args.benchmark_steps and epoch and epoch % trainer.checkpoint_interval == 0:
                atomic_save(resume_file, dict(epoch=epoch, model=trainer.model.state_dict(),
                    optimizer=optim.state_dict(), python_rng=random.getstate(),
                    cpu_rng=torch.get_rng_state(), gpu_rng=torch.cuda.get_rng_state()))
                print(f"Completed epoch {epoch}", flush=True)
        torch.cuda.synchronize()
        if args.benchmark_steps:
            elapsed = perf_counter() - timer
            rate = elapsed / args.benchmark_steps
            result = dict(measured_steps=args.benchmark_steps, warmup=args.warmup,
                          measured_seconds=elapsed, seconds_per_update=rate,
                          estimated_gpu_hours_per_seed=rate * trainer.num_epochs / 3600)
            atomic_json(out/"timing.json", result)
            print(json.dumps(result), flush=True)
            return
        best = find_optimal_checkpoint(read_record(out/"Train_record.txt"), selection["keys"], candidates)
        checkpoint = out/f"checkpoint_{best}.pt"
        assert checkpoint.exists()
        result = dict(seed=args.seed, updates=trainer.num_epochs,
                      selected_epoch=best, selected_checkpoint=checkpoint.name,
                      sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest())
        atomic_json(out/"complete.json", result)
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
