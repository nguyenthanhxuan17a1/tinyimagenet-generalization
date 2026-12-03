"""BUOC 4 - Chay 2 baseline chinh thuc: B0 = TinyPlain-18, B1 = TinyResidual-18.

Chay:  python buoc4_chay_baseline.py --root <...> --out runs --lr 0.05

Ca hai deu A0 (khong augmentation) va R0 (khong weight decay, dropout 0,
label smoothing 0), moi cai 3 seed => 6 lan huan luyen.

Chay lai duoc nhieu lan: run nao da xong thi tu dong bo qua. Neu phien Kaggle
bi ngat giua chung, chi can chay lai dong lenh nay.
Ket qua tung run nam trong <out>/<ten_run>/, dung lai cho:
  - Xuan: Q1-P18 va Q1-R18
  - Quan: o C00 cua bang 2x2
"""
import argparse
import json
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tiny_study as ts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", default="runs")
    ap.add_argument("--lr", type=float, default=0.05, help="lay tu buoc 3")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--seeds", default="17,29,43")
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--kien-truc", default="ca", choices=["ca", "plain", "residual"],
                    help="chi chay mot ho mang; dung khi muon doc lap voi buoc khoi phuc")
    ap.add_argument("--chi-chay", type=int, default=0,
                    help="chi chay toi da N run roi dung (de vua mot phien GPU)")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    seeds = [int(s) for s in args.seeds.split(",")]

    cong_viec = []
    for skip in (False, True):
        for seed in seeds:
            ten = f"{'residual' if skip else 'plain'}_D18_A0_R0_seed{seed}"
            cong_viec.append((ten, skip, seed))

    print("=" * 72)
    print("BUOC 4 - CHAY 2 BASELINE CHINH THUC")
    print(f"B0 = TinyPlain-18 | B1 = TinyResidual-18")
    print(f"lr = {args.lr} | {args.epochs} epoch | batch {args.batch} | seed {seeds}")
    print(f"Tong {len(cong_viec)} lan huan luyen")
    if args.kien_truc != "ca":
        print(f"CHI CHAY ho mang: {args.kien_truc.upper()} (bo qua ho con lai)")
    print("=" * 72)

    da_chay = 0
    for ten, skip, seed in cong_viec:
        run_dir = out / ten
        if (run_dir / "last.pt").exists() and (run_dir / "history.json").exists():
            print(f"\n>>> BO QUA {ten} (da chay xong)")
            continue
        if args.kien_truc == "plain" and skip:
            continue
        if args.kien_truc == "residual" and not skip:
            print(f"\n>>> BO QUA {ten} (dang chi chay ho residual)")
            continue
        if run_dir.exists():
            print(f"\n>>> {ten} chay do dang tu lan truoc -> xoa va chay lai")
            shutil.rmtree(run_dir)
        if args.chi_chay and da_chay >= args.chi_chay:
            print(f"\n>>> DUNG: da chay du {args.chi_chay} run trong phien nay.")
            print("    Chay lai chinh dong lenh nay o phien sau de lam tiep.")
            break

        print(f"\n{'=' * 72}")
        print(f">>> CHAY {ten}  ({da_chay + 1}/{len(cong_viec)})")
        print("=" * 72)
        t0 = time.perf_counter()
        ts.run(args.root, str(run_dir), depth=18, skip=skip, aug=False,
               wd=0.0, dropout=0.0, smooth=0.0, seed=seed,
               epochs=args.epochs, batch=args.batch, lr=args.lr,
               workers=args.workers)
        print(f">>> XONG {ten} sau {(time.perf_counter() - t0) / 60:.1f} phut")
        da_chay += 1

    # ------------------------------------------------------------- tong hop
    print("\n" + "=" * 72)
    print("TINH HINH CAC RUN")
    print("=" * 72)
    xong = []
    for ten, skip, seed in cong_viec:
        run_dir = out / ten
        if (run_dir / "last.pt").exists() and (run_dir / "history.json").exists():
            hist = json.loads((run_dir / "history.json").read_text())
            cuoi = hist[-1]
            tot = max(hist, key=lambda r: r["dev_top1"])
            xong.append({"ten": ten, "kien_truc": "Residual" if skip else "Plain",
                         "seed": seed, "epochs": len(hist),
                         "dev_top1_tot_nhat": tot["dev_top1"],
                         "epoch_tot_nhat": tot["epoch"],
                         "train_clean_ce_cuoi": cuoi.get("train_clean_ce"),
                         "train_clean_top1_cuoi": cuoi.get("train_clean_top1"),
                         "dev_top1_cuoi": cuoi["dev_top1"]})
            print(f"  [XONG]  {ten}")
        else:
            print(f"  [CHUA]  {ten}")

    if len(xong) < len(cong_viec):
        print(f"\nCon {len(cong_viec) - len(xong)} run chua chay. "
              "Chay lai dong lenh nay de lam tiep.")
        return

    import statistics as st
    print("\n" + "=" * 72)
    print("BANG BASELINE (val_dev, trung binh +/- do lech chuan qua 3 seed)")
    print("=" * 72)
    bang = {}
    for kt in ("Plain", "Residual"):
        rs = [r for r in xong if r["kien_truc"] == kt]
        top1 = [r["dev_top1_tot_nhat"] for r in rs]
        ce = [r["train_clean_ce_cuoi"] for r in rs if r["train_clean_ce_cuoi"] is not None]
        bang[kt] = {
            "dev_top1_mean": round(st.mean(top1), 2),
            "dev_top1_sd": round(st.stdev(top1), 2) if len(top1) > 1 else 0.0,
            "train_clean_ce_mean": round(st.mean(ce), 4) if ce else None,
            "train_clean_ce_sd": round(st.stdev(ce), 4) if len(ce) > 1 else 0.0,
            "tung_seed_top1": [round(v, 2) for v in top1],
        }
        print(f"{kt + '-18':<14} val_dev top-1 = {bang[kt]['dev_top1_mean']:.2f} "
              f"+/- {bang[kt]['dev_top1_sd']:.2f}   "
              f"train_clean CE = {bang[kt]['train_clean_ce_mean']}")
        print(f"{'':14} tung seed: {bang[kt]['tung_seed_top1']}")

    # so sanh ghep cap theo seed
    print("\nSo sanh ghep cap theo tung seed (Residual - Plain):")
    hieu = []
    for s in [int(x) for x in args.seeds.split(",")]:
        p = next(r for r in xong if r["kien_truc"] == "Plain" and r["seed"] == s)
        q = next(r for r in xong if r["kien_truc"] == "Residual" and r["seed"] == s)
        d = q["dev_top1_tot_nhat"] - p["dev_top1_tot_nhat"]
        hieu.append(d)
        print(f"    seed {s}: {p['dev_top1_tot_nhat']:.2f} -> {q['dev_top1_tot_nhat']:.2f} "
              f"= {d:+.2f} diem")
    print(f"    trung binh chenh lech: {st.mean(hieu):+.2f} "
          f"+/- {st.stdev(hieu) if len(hieu) > 1 else 0:.2f} diem phan tram")
    if all(d > 0 for d in hieu):
        print(f"    => Residual thang o CA {len(hieu)} seed")
    elif all(d < 0 for d in hieu):
        print(f"    => Plain thang o CA {len(hieu)} seed - kiem tra lai cau hinh truoc khi ket luan")
    else:
        print("    => Khong nhat quan giua cac seed - chenh lech nho so voi dao dong")

    (out / "bang_baseline.json").write_text(json.dumps(
        {"bang": bang, "tung_run": xong, "chenh_lech_ghep_cap": hieu,
         "lr": args.lr, "epochs": args.epochs}, indent=1, ensure_ascii=False))
    print(f"\nDa luu bang_baseline.json trong {out.resolve()}")
    print("Buoc tiep theo: chay buoc5_bieu_do.py de ve learning curve cho bao cao.")


if __name__ == "__main__":
    main()
