"""BUOC 3 - Chay thu (pilot) de chon learning rate chung cho CA NHOM.

Chay:  python buoc3_pilot_lr.py --root <...> --out runs_pilot

Y tuong: chay ngan (mac dinh 15 epoch) ca Plain-18 lan Residual-18 voi 3 muc
learning rate 0,01 / 0,05 / 0,1, roi chon muc tot nhat tren val_dev.
QUAN TRONG: chon tren val_dev, KHONG duoc nhin eval_holdout.
Da chon xong thi moi nguoi trong nhom deu dung chung muc do.

Ket qua luu vao <out>/ket_qua_pilot.csv va <out>/pilot_learning_rate.png
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tiny_study as ts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", default="runs_pilot")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--lrs", default="0.01,0.05,0.1")
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    lrs = [float(v) for v in args.lrs.split(",")]

    print("=" * 72)
    print(f"BUOC 3 - PILOT LEARNING RATE ({args.epochs} epoch moi cau hinh)")
    print(f"Learning rate thu: {lrs}")
    print(f"Tong cong {2 * len(lrs)} lan chay ngan")
    print("=" * 72)

    ket_qua = []
    for skip in (False, True):
        ten_kt = "Residual" if skip else "Plain"
        for lr in lrs:
            run_dir = out / f"pilot_{ten_kt.lower()}_D18_lr{lr}_seed{args.seed}"
            if (run_dir / "history.json").exists():
                print(f"\n>>> BO QUA {run_dir.name} (da chay roi)")
            else:
                print(f"\n>>> CHAY {ten_kt}-18, lr = {lr}")
                t0 = time.perf_counter()
                ts.run(args.root, str(run_dir), depth=18, skip=skip, aug=False,
                       wd=0.0, seed=args.seed, epochs=args.epochs,
                       batch=args.batch, lr=lr, workers=args.workers)
                print(f"    xong sau {(time.perf_counter() - t0) / 60:.1f} phut")

            hist = json.loads((run_dir / "history.json").read_text())
            cuoi = hist[-1]
            tot_nhat = max(hist, key=lambda r: r["dev_top1"])
            ket_qua.append({
                "kien_truc": ten_kt, "lr": lr,
                "dev_top1_cuoi": round(cuoi["dev_top1"], 2),
                "dev_top1_tot_nhat": round(tot_nhat["dev_top1"], 2),
                "epoch_tot_nhat": tot_nhat["epoch"],
                "dev_ce_cuoi": round(cuoi["dev_ce"], 4),
                "train_loss_cuoi": round(cuoi["train_data_loss"], 4),
                "giay_moi_epoch": round(
                    sum(r["seconds_including_eval"] for r in hist) / len(hist), 1),
            })

    with (out / "ket_qua_pilot.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(ket_qua[0]))
        w.writeheader()
        w.writerows(ket_qua)

    print("\n" + "=" * 72)
    print("KET QUA PILOT (chon theo val_dev top-1, KHONG nhin holdout)")
    print("=" * 72)
    print(f"{'Kien truc':<10}{'LR':>8}{'top1 cuoi':>12}{'top1 tot nhat':>16}"
          f"{'train loss':>13}{'giay/epoch':>12}")
    for r in ket_qua:
        print(f"{r['kien_truc']:<10}{r['lr']:>8}{r['dev_top1_cuoi']:>12}"
              f"{r['dev_top1_tot_nhat']:>16}{r['train_loss_cuoi']:>13}"
              f"{r['giay_moi_epoch']:>12}")

    # chon lr tot nhat: trung binh thu hang tren ca hai kien truc
    diem = {}
    for lr in lrs:
        rs = [r for r in ket_qua if r["lr"] == lr]
        diem[lr] = sum(r["dev_top1_tot_nhat"] for r in rs) / len(rs)
    lr_chon = max(diem, key=diem.get)
    print("\nTrung binh val_dev top-1 tot nhat theo learning rate:")
    for lr, v in diem.items():
        print(f"    lr = {lr:<8} -> {v:.2f}%" + ("   <== CAO NHAT" if lr == lr_chon else ""))
    print(f"\n==> DE XUAT dung lr = {lr_chon} cho MOI run chinh cua ca nhom.")
    print("    Neu hai muc chenh nhau khong dang ke, chon muc on dinh hon cho ca hai kien truc.")

    giay = sum(r["giay_moi_epoch"] for r in ket_qua) / len(ket_qua)
    print(f"\nThoi gian trung binh: {giay:.0f} giay/epoch (da gom ca danh gia)")
    print(f"    mot run 100 epoch   ~ {giay * 100 / 3600:.1f} gio")
    print(f"    6 run baseline      ~ {giay * 100 * 6 / 3600:.1f} gio GPU")
    print(f"    ca nhom ~32 run     ~ {giay * 100 * 32 / 3600:.0f} gio GPU")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axs = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
        mau = {0.01: "#2a78d6", 0.05: "#eb6834", 0.1: "#1baf7a"}
        for ax, skip in zip(axs, (False, True)):
            ten_kt = "Residual" if skip else "Plain"
            for lr in lrs:
                rd = out / f"pilot_{ten_kt.lower()}_D18_lr{lr}_seed{args.seed}"
                hist = json.loads((rd / "history.json").read_text())
                ax.plot([r["epoch"] for r in hist], [r["dev_top1"] for r in hist],
                        lw=2, label=f"lr = {lr}",
                        color=mau.get(lr, None))
            ax.set_title(f"{ten_kt}-18", fontsize=11)
            ax.set_xlabel("epoch")
            ax.grid(axis="y", color="#e4e3df", lw=0.6)
            ax.legend(frameon=False, fontsize=9)
        axs[0].set_ylabel("val_dev top-1 (%)")
        fig.suptitle(f"Pilot learning rate ({args.epochs} epoch, seed {args.seed})", fontsize=11)
        fig.tight_layout()
        fig.savefig(out / "pilot_learning_rate.png", dpi=150, bbox_inches="tight")
        print(f"\nDa ve bieu do: {out / 'pilot_learning_rate.png'}")
    except Exception as e:
        print(f"(khong ve duoc bieu do: {e})")

    (out / "lr_da_chon.json").write_text(json.dumps(
        {"lr_de_xuat": lr_chon, "diem": diem, "epochs_pilot": args.epochs}, indent=1))
    print(f"File da luu trong: {out.resolve()}")


if __name__ == "__main__":
    main()
