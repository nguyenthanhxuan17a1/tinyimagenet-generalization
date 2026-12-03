"""BUOC 5 - Ve bieu do va xuat bang cho phan bao cao cua Huy.

Chay:  python buoc5_bieu_do.py --out runs

Tao ra:
  <out>/hinh_learning_curve_baseline.png  - train loss va val_dev top-1 theo epoch
  <out>/hinh_so_sanh_baseline.png         - cot so sanh B0 va B1 kem dao dong seed
  <out>/bang_baseline.csv                 - bang de dan vao bao cao
"""
import argparse
import csv
import json
import statistics as st
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, ORANGE, GRID, INK2 = "#2a78d6", "#eb6834", "#e4e3df", "#52514e"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs")
    ap.add_argument("--seeds", default="17,29,43")
    args = ap.parse_args()
    out = Path(args.out)
    seeds = [int(s) for s in args.seeds.split(",")]

    du_lieu = {}
    for kt, tien_to in (("Plain", "plain"), ("Residual", "residual")):
        du_lieu[kt] = {}
        for s in seeds:
            f = out / f"{tien_to}_D18_A0_R0_seed{s}" / "history.json"
            if f.exists():
                du_lieu[kt][s] = json.loads(f.read_text())
            else:
                print(f"[CANH BAO] thieu {f}")
    if not any(du_lieu[k] for k in du_lieu):
        print("Khong tim thay run nao. Chay buoc 4 truoc.")
        return

    # ------------------------------------------------------- learning curve
    fig, axs = plt.subplots(1, 2, figsize=(11.5, 3.8))
    for kt, mau in (("Plain", BLUE), ("Residual", ORANGE)):
        for i, (s, hist) in enumerate(sorted(du_lieu[kt].items())):
            ep = [r["epoch"] for r in hist]
            axs[0].plot(ep, [r["train_data_loss"] for r in hist], color=mau, lw=1.6,
                        alpha=0.9 if i == 0 else 0.45,
                        label=f"{kt}-18" if i == 0 else None)
            axs[1].plot(ep, [r["dev_top1"] for r in hist], color=mau, lw=1.6,
                        alpha=0.9 if i == 0 else 0.45,
                        label=f"{kt}-18" if i == 0 else None)
    axs[0].set_xlabel("epoch"); axs[0].set_ylabel("train loss (cross-entropy)")
    axs[0].set_title("Loss tren tap train", fontsize=10)
    axs[1].set_xlabel("epoch"); axs[1].set_ylabel("val_dev top-1 (%)")
    axs[1].set_title("Do chinh xac tren val_dev", fontsize=10)
    for ax in axs:
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, fontsize=9)
    fig.suptitle(f"Hai baseline A0R0, D=18, {len(seeds)} seed "
                 "(duong dam = seed dau, duong mo = cac seed con lai)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "hinh_learning_curve_baseline.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] {out / 'hinh_learning_curve_baseline.png'}")

    # ------------------------------------------------------- bang + cot
    hang = []
    for kt in ("Plain", "Residual"):
        if not du_lieu[kt]:
            continue
        top1, ce, tacc = [], [], []
        for s, hist in sorted(du_lieu[kt].items()):
            tot = max(hist, key=lambda r: r["dev_top1"])
            cuoi = hist[-1]
            top1.append(tot["dev_top1"])
            if cuoi.get("train_clean_ce") is not None:
                ce.append(cuoi["train_clean_ce"])
            if cuoi.get("train_clean_top1") is not None:
                tacc.append(cuoi["train_clean_top1"])
            hang.append({"cau_hinh": f"{kt}-18", "seed": s,
                         "val_dev_top1_tot_nhat": round(tot["dev_top1"], 2),
                         "epoch_tot_nhat": tot["epoch"],
                         "val_dev_top1_cuoi": round(cuoi["dev_top1"], 2),
                         "train_clean_ce_cuoi": round(cuoi["train_clean_ce"], 4)
                         if cuoi.get("train_clean_ce") is not None else "",
                         "train_clean_top1_cuoi": round(cuoi["train_clean_top1"], 2)
                         if cuoi.get("train_clean_top1") is not None else "",
                         "gap_diem": round(cuoi["train_clean_top1"] - cuoi["dev_top1"], 2)
                         if cuoi.get("train_clean_top1") is not None else ""})
        sd = st.stdev(top1) if len(top1) > 1 else 0.0
        hang.append({"cau_hinh": f"{kt}-18", "seed": "mean +/- SD",
                     "val_dev_top1_tot_nhat": f"{st.mean(top1):.2f} +/- {sd:.2f}",
                     "epoch_tot_nhat": "", "val_dev_top1_cuoi": "",
                     "train_clean_ce_cuoi": f"{st.mean(ce):.4f}" if ce else "",
                     "train_clean_top1_cuoi": f"{st.mean(tacc):.2f}" if tacc else "",
                     "gap_diem": f"{st.mean(tacc) - st.mean(top1):.2f}" if tacc else ""})

    with (out / "bang_baseline.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(hang[0]))
        w.writeheader()
        w.writerows(hang)
    print(f"[OK] {out / 'bang_baseline.csv'}")

    fig, ax = plt.subplots(figsize=(5.4, 3.6))
    ten, mean, sd, mau = [], [], [], []
    for kt, m in (("Plain", BLUE), ("Residual", ORANGE)):
        if not du_lieu[kt]:
            continue
        v = [max(h, key=lambda r: r["dev_top1"])["dev_top1"] for h in du_lieu[kt].values()]
        ten.append(f"{kt}-18"); mean.append(st.mean(v))
        sd.append(st.stdev(v) if len(v) > 1 else 0.0); mau.append(m)
    bars = ax.bar(ten, mean, yerr=sd, capsize=6, color=mau, width=0.5)
    for b, m_, s_ in zip(bars, mean, sd):
        ax.text(b.get_x() + b.get_width() / 2, m_ + s_ + 0.4,
                f"{m_:.2f} ± {s_:.2f}", ha="center", fontsize=9.5)
    ax.set_ylim(0, max(m_ + s_ for m_, s_ in zip(mean, sd)) * 1.22)
    ax.set_ylabel("val_dev top-1 (%)")
    ax.set_title(f"Hai baseline, mean ± SD qua {len(seeds)} seed", fontsize=10)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "hinh_so_sanh_baseline.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] {out / 'hinh_so_sanh_baseline.png'}")

    print("\nDan 2 hinh va bang CSV nay vao muc Ket qua baseline trong bao cao.")


if __name__ == "__main__":
    main()
