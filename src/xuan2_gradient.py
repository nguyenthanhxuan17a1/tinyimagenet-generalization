"""XUAN - BUOC 2: do DO LON GRADIENT theo tung khoi (bang chung co che cho Q1).

Chay:  python xuan2_gradient.py --root <...> --out grad

Buoc nay RE: khoang 15 - 25 phut cho ca 6 cau hinh, khong can huan luyen day du.
Nhung no cho bang chung TRUC TIEP ve CO CHE - thu ma bang do chinh xac khong
cho duoc. Thay rat hay hoi "vi sao duong tat giup duoc?" - day la cau tra loi
co so lieu kem theo.

==========================================================================
DO CAI GI, VA VI SAO DO NHU VAY
==========================================================================
Y dinh ban dau cua phep do la kiem tra hien tuong vanishing gradient: gradient
teo dan khi lan nguoc ve phia dau mang.

NHUNG so sanh do lon gradient THO giua cac tang la KHONG HOP LE. Tang stem
chay o 64x64 voi 3 kenh dau vao, tang cuoi chay o 8x8 voi 256 kenh - moi trong
so o hai tang do nhan duoc so luong dong gop khac han nhau, nen gradient tho
cua chung khong cung mot thang do. Neu bao cao so tho roi ket luan, thay chi
can hoi "vi sao em so duoc hai con so o hai tang khac kich thuoc?" la bi.

Vi vay script nay do DAI LUONG KHONG THU NGUYEN:

    r_i = RMS(gradient cua trong so khoi i) / RMS(trong so khoi i)

r_i la do lon buoc cap nhat TUONG DOI so voi chinh trong so do. No khong phu
thuoc vao kich thuoc tang, nen so sanh duoc giua cac tang va giua cac mo hinh.

Hai con so de bao cao, ca hai deu hop le:

  (1) DO DONG DEU  = max(r_i) / min(r_i) tren toan bo cac khoi.
      So cang LON = gradient cang khong deu giua cac tang = cac tang duoc hoc
      voi toc do rat khac nhau = bai toan toi uu hoa kho hon.
      Du doan: TinyPlain co do dong deu XAU DI khi do sau tang; TinyResidual
      thi it xau di hon.

  (2) TY LE r_i(residual) / r_i(plain) tai TUNG khoi, o CUNG do sau.
      Day la so sanh chuan nhat: hai kien truc co y het kich thuoc tang, nen
      so cung mot khoi la so apples-to-apples. Ty le > 1 tai cac khoi dau
      mang nghia la duong tat dua gradient ve dau mang manh hon.

==========================================================================
PHAI DOC TRUOC KHI VIET BAO CAO
==========================================================================
Mang nay co BatchNorm sau MOI conv. BatchNorm da giam nhe hien tuong vanishing
gradient san roi. Dung ky vong thay gradient teo di hang nghin lan nhu cac mang
sau khong co BatchNorm trong cac bai bao cu.

Neu do ra chenh lech vua phai: do la ket qua DUNG, khong phai code sai. Viet
dung nhu do duoc.

Neu khong thay chenh lech dang ke: ket luan trung thuc la "o quy mo va cau hinh
nay, BatchNorm da xu ly phan lon van de truyen gradient, nen loi the quan sat
duoc cua duong tat den tu dieu kien toi uu hoa khac chu khong phai tu vanishing
gradient". Do VAN LA mot ket luan tot va dung - no loai tru duoc mot gia thuyet.
Tuyet doi khong bia so lon hon cho dep.
"""
import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tiny_study as ts

BO_CUC = {10: [1, 1, 1, 1], 18: [2, 2, 2, 2], 34: [3, 4, 6, 3]}


def diem_do(model, depth):
    """[(nhan, tensor)] - conv dau tien cua stem va cua TUNG khoi."""
    ra = [("stem", model.stem[0].weight)]
    i = 0
    for stage, count in enumerate(BO_CUC[depth], start=1):
        for k in range(count):
            ra.append((f"s{stage}b{k + 1}", model.body[i].main[0].weight))
            i += 1
    return ra


def do_mot_cau_hinh(root, depth, skip, seed, so_batch, batch, workers,
                    buoc_warm, split_seed):
    ts.seed_all(seed)
    train, _, _, _ = ts.make_splits(root, split_seed)
    loader = ts.make_loader(train, False, True, batch, workers, seed + 1000)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ts.TinyNet(depth, skip, 0.0).to(device)
    crit = nn.CrossEntropyLoss()
    opt = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
    moc = diem_do(model, depth)
    model.train()

    def rms(t):
        return float(t.pow(2).mean().sqrt())

    def mot_vong(so_lan, cap_nhat):
        tong_g = {n: 0.0 for n, _ in moc}
        dem = 0
        it = iter(loader)
        while dem < so_lan:
            try:
                lo = next(it)
            except StopIteration:
                it = iter(loader)
                continue
            x, y = lo[0].to(device), lo[1].to(device)
            opt.zero_grad(set_to_none=True)
            crit(model(x), y).backward()
            for n, w in moc:
                if w.grad is not None:
                    tong_g[n] += rms(w.grad)
            if cap_nhat:
                opt.step()
            dem += 1
        g = {n: tong_g[n] / dem for n, _ in moc}
        w = {n: rms(t.detach()) for n, t in moc}
        r = {n: (g[n] / w[n] if w[n] else float("nan")) for n, _ in moc}
        return {"grad_rms": g, "weight_rms": w, "ty_le_grad_tren_weight": r}

    luc_dau = mot_vong(so_batch, cap_nhat=False)
    if buoc_warm:
        mot_vong(buoc_warm, cap_nhat=True)
    sau = mot_vong(so_batch, cap_nhat=False)
    return {"luc_khoi_tao": luc_dau, "sau_warmup": sau,
            "nhan": [n for n, _ in moc],
            "parameters": sum(p.numel() for p in model.parameters())}


def do_dong_deu(r, nhan):
    vals = [r[n] for n in nhan if r[n] == r[n]]
    return (max(vals) / min(vals)) if vals and min(vals) > 0 else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", default="grad")
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--split-seed", type=int, default=2026)
    ap.add_argument("--so-batch", type=int, default=30,
                    help="so mini-batch lay trung binh moi lan do")
    ap.add_argument("--buoc-warmup", type=int, default=200,
                    help="so buoc cap nhat truoc khi do lan 2 (0 = bo qua)")
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--do-sau", default="10,18,34")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    do_saus = [int(d) for d in args.do_sau.split(",")]

    print("=" * 84)
    print("XUAN - DO GRADIENT THEO TUNG KHOI")
    print(f"seed {args.seed} | trung binh {args.so_batch} mini-batch "
          f"| warmup {args.buoc_warmup} buoc | batch {args.batch}")
    print("Dai luong chinh: r = RMS(gradient) / RMS(trong so) - khong thu nguyen")
    print("=" * 84)

    kq = {}
    for depth in do_saus:
        for skip in (False, True):
            ten = f"{'residual' if skip else 'plain'}_D{depth}"
            print(f"\n>>> Dang do {ten} ...", flush=True)
            kq[ten] = do_mot_cau_hinh(
                args.root, depth, skip, args.seed, args.so_batch,
                args.batch, args.workers, args.buoc_warmup, args.split_seed)
            print(f"    xong ({kq[ten]['parameters']:,} tham so, "
                  f"{len(kq[ten]['nhan'])} diem do)")

    (out / "gradient.json").write_text(json.dumps(kq, indent=1))

    for gd, nhan_gd in (("luc_khoi_tao", "LUC MOI KHOI TAO"),
                        ("sau_warmup", f"SAU {args.buoc_warmup} BUOC CAP NHAT")):
        print("\n" + "=" * 84)
        print(f"DO DONG DEU CUA GRADIENT - {nhan_gd}")
        print("  = max(r) / min(r) tren cac khoi. So cang LON = cang khong deu.")
        print("=" * 84)
        print(f"{'Do sau':<9}{'TinyPlain':>14}{'TinyResidual':>16}"
              f"{'Ben nao deu hon':>26}")
        for d in do_saus:
            p, r = kq.get(f"plain_D{d}"), kq.get(f"residual_D{d}")
            if not (p and r):
                continue
            dp = do_dong_deu(p[gd]["ty_le_grad_tren_weight"], p["nhan"])
            dr = do_dong_deu(r[gd]["ty_le_grad_tren_weight"], r["nhan"])
            if dr < dp:
                ket = f"residual deu hon {dp / dr:.2f} lan"
            elif dp < dr:
                ket = f"plain deu hon {dr / dp:.2f} lan"
            else:
                ket = "bang nhau"
            print(f"D = {d:<5}{dp:>14.1f}{dr:>16.1f}{ket:>26}")

        print("\n  Xu huong theo do sau (do dong deu co XAU DI khi sau hon khong?)")
        for kt in ("plain", "residual"):
            day = []
            for d in do_saus:
                v = kq.get(f"{kt}_D{d}")
                if v:
                    day.append((d, do_dong_deu(
                        v[gd]["ty_le_grad_tren_weight"], v["nhan"])))
            if len(day) >= 2:
                mo = " -> ".join(f"D{d}: {x:.1f}" for d, x in day)
                lan = day[-1][1] / day[0][1] if day[0][1] else float("nan")
                xu = (f"XAU DI {lan:.1f} lan" if lan > 1.1
                      else "khong xau di dang ke")
                print(f"    {'TinyPlain' if kt == 'plain' else 'TinyResidual':<14}"
                      f"{mo}   => {xu}")
        print("    (so sanh HAI muc tang nay voi nhau: ben nao tang it hon thi ben")
        print("     do chiu anh huong cua do sau it hon - do la luan diem chinh.)"
              )

        print("\n" + "-" * 84)
        print(f"TY LE r(residual) / r(plain) TAI TUNG KHOI - {nhan_gd}")
        print("  Doc theo XU HUONG tu stem xuong khoi cuoi, dung doc so le te.")
        print("  Ty le TANG dan tu stem xuong cuoi = duong tat don gradient ve")
        print("  phia cac tang SAU thay vi don het o dau mang (profile phang hon).")
        print("-" * 84)
        for d in do_saus:
            p, r = kq.get(f"plain_D{d}"), kq.get(f"residual_D{d}")
            if not (p and r):
                continue
            rp = p[gd]["ty_le_grad_tren_weight"]
            rr = r[gd]["ty_le_grad_tren_weight"]
            print(f"\n  D = {d}")
            for n in p["nhan"]:
                ty = rr[n] / rp[n] if rp[n] else float("nan")
                thanh = "#" * min(40, max(1, int(round(ty * 10))))
                print(f"    {n:<8}{rp[n]:>11.3e}{rr[n]:>11.3e}"
                      f"{ty:>8.2f}x  {thanh}")

    print("\n" + "=" * 84)
    print("CACH DOC KET QUA - LAM THEO DUNG BA BUOC NAY")
    print("=" * 84)
    print("  1. Bang DO DONG DEU: so TinyPlain giua D10 - D18 - D34.")
    print("     Neu so TANG theo do sau: mang cang sau thi cac tang cang duoc hoc")
    print("     voi toc do chenh lech nhau, tuc bai toan toi uu hoa kho hon.")
    print("  2. Cung bang do, so TinyPlain voi TinyResidual o CUNG do sau.")
    print("     Residual co so nho hon = gradient deu hon = de toi uu hon.")
    print("  3. Bang TY LE tung khoi: xem loi the tap trung o khoi NAO.")
    print("     Ty le TANG dan tu stem xuong khoi cuoi nghia la residual phan bo")
    print("     lai gradient ve phia cac tang sau. Ty le GIAM dan nghia la nguoc")
    print("     lai. Bao cao dung xu huong quan sat duoc, khong phai xu huong")
    print("     mong doi.")
    print("\n  KHONG bao cao gradient tho giua cac tang khac kich thuoc. Chi bao")
    print("  cao ty le r, va chi so cung mot khoi giua hai kien truc.")
    ve_bieu_do(kq, do_saus, out)
    print(f"\nDa luu gradient.json va hinh_gradient.png trong {out.resolve()}")


def ve_bieu_do(kq, do_saus, out):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except Exception as e:
        print(f"\nKhong ve duoc bieu do: {e}")
        return
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                         "axes.spines.top": False, "axes.spines.right": False})
    co = [d for d in do_saus if f"plain_D{d}" in kq and f"residual_D{d}" in kq]
    if not co:
        return
    fig, axs = plt.subplots(1, len(co), figsize=(4.7 * len(co), 3.9))
    axs = np.atleast_1d(axs)
    for ax, d in zip(axs, co):
        for kt, mau in (("plain", "#2a78d6"), ("residual", "#eb6834")):
            v = kq[f"{kt}_D{d}"]
            r = v["luc_khoi_tao"]["ty_le_grad_tren_weight"]
            ys = [r[n] for n in v["nhan"]]
            ax.plot(range(len(ys)), ys, marker="o", ms=4, lw=1.8, color=mau,
                    label="TinyPlain" if kt == "plain" else "TinyResidual")
        v = kq[f"plain_D{d}"]
        ax.set_xticks(range(len(v["nhan"])))
        ax.set_xticklabels(v["nhan"], rotation=90, fontsize=7)
        ax.set_yscale("log"); ax.set_title(f"D = {d}", fontsize=10)
        ax.grid(color="#e4e3df", lw=0.6); ax.set_axisbelow(True)
        ax.legend(frameon=False, fontsize=8)
    axs[0].set_ylabel("r = RMS(gradient) / RMS(trong so)")
    fig.suptitle("Do lon buoc cap nhat tuong doi tai tung khoi, luc moi khoi tao\n"
                 "(duong cang phang = gradient cang deu giua cac tang)",
                 fontsize=10.5)
    fig.tight_layout(rect=[0, 0, 1, 0.9])
    fig.savefig(out / "hinh_gradient.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
