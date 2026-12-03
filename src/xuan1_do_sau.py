"""XUAN - BUOC 1: khao sat DO SAU (cau hoi Q1 cua de bai).

Chay:  python xuan1_do_sau.py --root <...> --out runs --lr 0.1 --epochs 60

Y tuong: giu NGUYEN moi thu tru DO SAU, roi so TinyPlain voi TinyResidual o
ba do sau D = 10, 18, 34. Neu ly thuyet degradation dung thi khi do sau tang,
TinyPlain se bat dau TOI UU KEM DI (train loss cao hon) con TinyResidual thi
khong. Do la bang chung chinh cho Q1.

QUAN TRONG - D = 18 KHONG CAN CHAY LAI:
    Huy da chay xong 6 run o D = 18 (plain/residual x seed 17/29/43), cung
    dung lr 0.1, 60 epoch, batch 128, split_seed 2026. Chi can gan notebook
    cua Huy vao Input roi chay buoc khoi phuc. Chay lai la phi 12 gio GPU.

NGAN SACH GPU (do tu run that cua Huy tren T4, suy ra theo so phep nhan):
    D = 10 :  248,9 M MACs = 0,45 lan D18  ->  khoang  60 s/epoch (plain)
                                                khoang  70 s/epoch (residual)
              => 1 run 60 epoch ~ 1,0 - 1,2 gio
    D = 18 :  550,9 M MACs                 ->  112 s/epoch (plain, DO THAT)
                                               130 s/epoch (residual, DO THAT)
              => 1 run ~ 1,9 - 2,2 gio   (DA CO SAN, khong chay)
    D = 34 : 1154,9 M MACs = 2,10 lan D18  ->  khoang 235 s/epoch (plain)
                                                khoang 275 s/epoch (residual)
              => 1 run 60 epoch ~ 3,9 - 4,6 gio

    Chay het 3 seed ca D10 va D34 = khoang 32 gio GPU > han muc 30 gio/tuan.
    Vi vay script nay chay theo THU TU UU TIEN, het quota thi dung giua chung
    van con ket qua dung duoc. KHONG duoc giam so epoch de chay cho nhanh:
    doi epoch la doi bien thi nghiem, ket qua het so sanh duoc voi Huy.

THU TU UU TIEN (script tu chay dung thu tu nay):
    Dot 1 (~10,7 gio) - du de ve duong cong do sau hoan chinh voi 1 seed:
        1. D34 plain  seed 17   <- quan trong nhat, cho thay degradation
        2. D34 residual seed 17 <- doi chung cua run tren
        3. D10 plain  seed 17
        4. D10 residual seed 17
    Dot 2 (~4,3 gio) - thanh sai so o do sau re tien:
        5-8. D10 plain/residual seed 29, 43
    Dot 3 (~8,5 gio) - thanh sai so o do sau quan trong:
        9-10. D34 plain/residual seed 29
    Dot 4 (~8,5 gio) - neu con quota:
        11-12. D34 plain/residual seed 43

Neu chi lam duoc den Dot 2 thi van viet duoc bao cao day du, chi can ghi ro
"D = 34 chi chay 1 seed, ket qua tham do" o muc han che.
"""
import argparse
import json
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tiny_study as ts

# (do sau, seed, dot uu tien) - thu tu trong danh sach nay la thu tu chay
UU_TIEN = [
    (34, 17, 1), (10, 17, 1),
    (10, 29, 2), (10, 43, 2),
    (34, 29, 3),
    (34, 43, 4),
]
GIAY_UOC = {(10, False): 60, (10, True): 70,
            (18, False): 112, (18, True): 130,
            (34, False): 235, (34, True): 275}


def ten_run(depth, skip, seed):
    return f"{'residual' if skip else 'plain'}_D{depth}_A0_R0_seed{seed}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", default="runs")
    ap.add_argument("--lr", type=float, default=0.1,
                    help="PHAI dung 0.1 giong Huy, khong duoc doi")
    ap.add_argument("--epochs", type=int, default=60,
                    help="PHAI dung 60 giong Huy, khong duoc doi")
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--split-seed", type=int, default=2026)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--den-dot", type=int, default=4,
                    help="chi chay cac dot uu tien <= gia tri nay")
    ap.add_argument("--chi-chay", type=int, default=2,
                    help="so run toi da moi lan commit (tranh gioi han 12 gio)")
    ap.add_argument("--chi-do-sau", default="",
                    help="chi chay mot vai do sau, vi du: 34  hoac  10,34")
    ap.add_argument("--chi-kien-truc", default="ca",
                    choices=["ca", "plain", "residual"])
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    loc_do_sau = {int(d) for d in args.chi_do_sau.split(",") if d.strip()}

    cong_viec = []
    for depth, seed, dot in UU_TIEN:
        if dot > args.den_dot:
            continue
        if loc_do_sau and depth not in loc_do_sau:
            continue
        for skip in (False, True):          # plain truoc, residual sau
            if args.chi_kien_truc == "plain" and skip:
                continue
            if args.chi_kien_truc == "residual" and not skip:
                continue
            cong_viec.append((ten_run(depth, skip, seed), depth, skip, seed, dot))

    print("=" * 78)
    print("XUAN - KHAO SAT DO SAU (Q1)")
    print(f"lr {args.lr} | {args.epochs} epoch | batch {args.batch} "
          f"| split_seed {args.split_seed}")
    print("=" * 78)
    print("D = 18 KHONG nam trong danh sach: dung lai 6 run cua Huy.")
    print()
    print(f"{'#':<4}{'Ten run':<34}{'Dot':<5}{'Uoc tinh':>12}")
    tong = 0.0
    for i, (ten, depth, skip, seed, dot) in enumerate(cong_viec, 1):
        gio = GIAY_UOC[(depth, skip)] * args.epochs / 3600
        tong += gio
        print(f"{i:<4}{ten:<34}{dot:<5}{gio:>9.1f} gio")
    print(f"{'':<43}{tong:>9.1f} gio  <- tong neu chay het")
    print(f"\nMoi lan commit chay toi da {args.chi_chay} run.")
    print("=" * 78)

    da_chay = 0
    for ten, depth, skip, seed, dot in cong_viec:
        run_dir = out / ten
        if (run_dir / "last.pt").exists() and (run_dir / "history.json").exists():
            print(f"\n>>> BO QUA {ten} (da chay xong)")
            continue
        if run_dir.exists():
            print(f"\n>>> {ten} chay do dang -> xoa va chay lai")
            shutil.rmtree(run_dir)
        if args.chi_chay and da_chay >= args.chi_chay:
            print(f"\n>>> DUNG: da chay du {args.chi_chay} run trong phien nay.")
            print("    Save Version lai de chay tiep nhung run con lai.")
            break

        gio = GIAY_UOC[(depth, skip)] * args.epochs / 3600
        print(f"\n{'=' * 78}")
        print(f">>> CHAY {ten}  (dot uu tien {dot}, uoc {gio:.1f} gio)")
        print("=" * 78)
        t0 = time.perf_counter()
        ts.run(args.root, str(run_dir), depth=depth, skip=skip, aug=False,
               wd=0.0, dropout=0.0, smooth=0.0, seed=seed,
               split_seed=args.split_seed, epochs=args.epochs,
               batch=args.batch, lr=args.lr, workers=args.workers)
        that = (time.perf_counter() - t0) / 60
        print(f">>> XONG {ten} sau {that:.1f} phut "
              f"(uoc {gio * 60:.0f} phut, lech {that - gio * 60:+.0f} phut)")
        da_chay += 1

    # ------------------------------------------------------------- tinh hinh
    print("\n" + "=" * 78)
    print("TINH HINH")
    print("=" * 78)
    xong, thieu = [], []
    for ten, depth, skip, seed, dot in cong_viec:
        if (out / ten / "history.json").exists():
            xong.append(ten)
            print(f"  [XONG]  {ten}")
        else:
            thieu.append((ten, dot))
            print(f"  [CHUA]  {ten}   (dot {dot})")

    # kiem tra da co D18 cua Huy chua
    co_d18 = sorted(p.name for p in out.glob("*_D18_*")
                    if (p / "history.json").exists())
    print(f"\nRun D = 18 tim thay trong {out}: {len(co_d18)}")
    for t in co_d18:
        print(f"  [CO]    {t}")
    if len(co_d18) < 6:
        print("  CANH BAO: chua du 6 run D = 18 cua Huy.")
        print("  Chay lai o KHOI PHUC trong notebook, hoac bao Huy share lai.")
        print("  Thieu D = 18 thi duong cong do sau bi khuyet diem giua.")

    if thieu:
        print(f"\nCon {len(thieu)} run chua chay. Save Version lai de lam tiep.")
    else:
        print("\nDa chay het. Chay xuan3_tong_hop.py de lap bang va ve bieu do.")


if __name__ == "__main__":
    main()
