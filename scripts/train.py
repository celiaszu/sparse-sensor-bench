"""Train and evaluate the U-Net baseline for one protocol run.

Quick check on a laptop CPU (a few minutes; not a protocol result):
    python scripts/train.py --system swe --epochs 2 --width 8 --max-train 256 --max-eval 64

Protocol run on a GPU:
    python scripts/train.py --system swe --grid-factor 4 --n-sensors 64 --placement clustered --noise 0.05 \
        --layout-seed 0 --train-seed 0 --epochs 20 --num-workers 4

Results go to results/<system>/<run name>/results.json.
"""
import argparse

from ssbench.data import SYSTEMS
from ssbench.sensors import AVAILABILITY, PLACEMENTS, SensorConfig
from ssbench.training import RunConfig, run


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--system", choices=sorted(SYSTEMS), default="swe")
    p.add_argument("--n-sensors", type=int, default=64)
    p.add_argument("--placement", choices=PLACEMENTS, default="clustered")
    p.add_argument("--noise", type=float, default=0.05, help="noise level x dataset channel std")
    p.add_argument("--availability", choices=AVAILABILITY, default="forecast_time")
    p.add_argument("--layout-seed", type=int, default=0)
    p.add_argument("--train-seed", type=int, default=0)
    p.add_argument("--no-sensors", action="store_true", help="grid input only")
    p.add_argument("--grid-factor", type=int, default=4,
                   help="coarsening of the grid input; 4 is the protocol, 1 (exact grid) a reference")
    p.add_argument("--width", type=int, default=32)
    p.add_argument("--depth", type=int, default=3)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--max-train", type=int, default=None, help="limit train examples (quick checks)")
    p.add_argument("--max-eval", type=int, default=None, help="limit val/test examples (quick checks)")
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--device", default="auto")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--split-dir", default="splits")
    p.add_argument("--out-dir", default=None)
    a = p.parse_args()

    sensors = SensorConfig(n_sensors=a.n_sensors, placement=a.placement, noise_level=a.noise,
                           availability=a.availability, seed=a.layout_seed)
    name = (f"unet{'' if a.no_sensors else '+sensors'}_g{a.grid_factor}_n{a.n_sensors}_{a.placement}_"
            f"noise{a.noise}_{a.availability}_layout{a.layout_seed}_seed{a.train_seed}")
    if a.max_train is not None or a.max_eval is not None:
        name += "_quick"
    cfg = RunConfig(system=a.system, sensors=sensors, train_seed=a.train_seed, use_sensors=not a.no_sensors,
                    grid_factor=a.grid_factor,
                    width=a.width, depth=a.depth, epochs=a.epochs, batch_size=a.batch_size, lr=a.lr,
                    max_train_examples=a.max_train, max_eval_examples=a.max_eval, num_workers=a.num_workers,
                    device=a.device, data_dir=a.data_dir, split_dir=a.split_dir,
                    out_dir=a.out_dir or f"results/{a.system}/{name}")
    run(cfg)


if __name__ == "__main__":
    main()
