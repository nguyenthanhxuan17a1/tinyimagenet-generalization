"""XUAN - BUOC 3: lap bang + ve bieu do cho khao sat do sau (Q1).

Chay:  python xuan3_tong_hop.py --runs runs --out tong_hop

Doc moi thu muc run trong --runs (ke ca 6 run D = 18 cua Huy), gom theo
(do sau, kien truc), roi tra loi ba cau theo dung thu tu:

  1. DEGRADATION CO XAY RA KHONG?
     So TRAIN LOSS giua cac do sau TRONG CUNG MOT KIEN TRUC.
     Neu TinyPlain-34 co train loss CAO HON TinyPlain-18 thi degradation da
     xay ra: mang sau hon lai toi uu kem hon, du ve ly thuyet no bieu dien
     duoc moi ham ma mang nong hon bieu dien duoc.
     ***Day la phep do dung cho degradation. KHONG dung do chinh xac test:
     do chinh xac test giam co the chi la qua khop, khac han van de.***

  2. DUONG TAT CO CHUA DUOC DEGRADATION KHONG?
     Neu TinyPlain suy giam theo do sau con TinyResidual thi khong (hoac it
     hon han) thi do la bang chung chinh cho Q1.

  3. DUONG TAT CO GIUP TOI UU NHANH HON KHONG, VA CO TANG THEO DO SAU KHONG?
     Dem so epoch dau tien dat tung nguong train loss, giong cach Huy lam o
     D = 18. Neu khoang cach epoch NOI RONG khi do sau tang thi loi the cua
     duong tat tang theo do sau.
"""
import argparse
import json
import statistics as st
from pathlib import Path

NGUONG = [2.0, 1.0, 0.5, 0.1, 0.01]
MAU = {"plain": "#2a78d6", "residual": "#eb6834"}
NHAN = {"plain": "TinyPlain", "residual": "TinyResidual"}


def doc_runs(thu_muc):
    nhom = {}
    for d in sorted(Path(thu_muc).iterdir()):
        hf, cf = d / "history.json", d / "config.json"
        if not (d.is_dir() and hf.exists() and cf.exists()):
            continue
        cfg = json.loads(cf.read_text())
        hist = json.loads(hf.read_text())
        if cfg.get("aug") or cfg.get("wd") or cfg.get("dropout") or cfg.get("smooth"):
            print(f"  BO QUA {d.name}: khong phai A0R0 "
                  f"(aug={cfg.get('aug')} wd={cfg.get('wd')} "
                  f"dropout={cfg.get('dropout')} smooth={cfg.get('smooth')})")
            continue
        key = (cfg["depth"], "residual" if cfg["skip"] else "plain")
        nhom.setdefault(key, []).append((d.name, cfg, hist))
    return nhom


def ep_dat(hist, nguong):
    return next((r["epoch"] for r in hist if r["train_data_loss"] < nguong), None)


def tb_sd(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return None, None, 0
    return st.mean(xs), (st.stdev(xs) if len(xs) > 1 else 0.0), len(xs)


def ghi(v, sd, n, chu_so=4):
    if v is None:
        return "—"
    s = f"{v:.{chu_so}f}"
    return s + (f" ± {sd:.{chu_so}f}" if n > 1 else "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="tong_hop")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    print("=" * 92)
    print("XUAN - TONG HOP KHAO SAT DO SAU")
    print("=" * 92)
    nhom = doc_runs(args.runs)
    if not nhom:
        print("Khong tim thay run nao. Kiem tra lai duong dan --runs.")
        return

    do_saus = sorted({d for d, _ in nhom})
    print(f"\nTim thay {sum(len(v) for v in nhom.values())} run A0R0 "
          f"o cac do sau {do_saus}")
    for (d, kt), v in sorted(nhom.items()):
        print(f"  D = {d:<3} {kt:<9} {len(v)} seed: "
              f"{', '.join(str(c['seed']) for _, c, _ in v)}")

    # ---------------------------------------------- kiem tra tinh dong nhat
    print("\n" + "-" * 92)
    print("KIEM TRA: moi run phai dung chung cong thuc (chi khac depth/skip/seed)")
    print("-" * 92)
    chung = {}
    canh_bao = []
    for (d, kt), v in sorted(nhom.items()):
        for ten, c, _ in v:
            for k in ("lr", "epochs", "batch", "split_seed"):
                chung.setdefault(k, {}).setdefault(c.get(k), []).append(ten)
    for k, vals in chung.items():
        if len(vals) > 1:
            canh_bao.append(k)
            print(f"  [LECH] {k}: {dict((kk, len(vv)) for kk, vv in vals.items())}")
            for kk, vv in vals.items():
                print(f"          {kk}: {', '.join(vv[:4])}"
                      + (" ..." if len(vv) > 4 else ""))
        else:
            print(f"  [OK]   {k} = {list(vals)[0]} tren tat ca run")
    if canh_bao:
        print("\n  *** CANH BAO: cac run KHONG dung chung cong thuc. Khong so sanh")
        print(f"      duoc cho den khi sua xong: {', '.join(canh_bao)} ***")

    # ---------------------------------------------- bang 1: degradation
    bang = {}
    for (d, kt), v in nhom.items():
        bang[(d, kt)] = {
            "train_loss": tb_sd([h[-1]["train_data_loss"] for _, _, h in v]),
            "train_clean_ce": tb_sd([h[-1].get("train_clean_ce") for _, _, h in v]),
            "train_clean_top1": tb_sd([h[-1].get("train_clean_top1") for _, _, h in v]),
            "dev_top1": tb_sd([max(r["dev_top1"] for r in h) for _, _, h in v]),
            "giay": tb_sd([st.mean(r["seconds_including_eval"] for r in h)
                           for _, _, h in v]),
            "params": next(c.get("parameters") for _, c, _ in v),
            "n": len(v),
        }
        for ng in NGUONG:
            bang[(d, kt)][f"ep{ng}"] = tb_sd([ep_dat(h, ng) for _, _, h in v])

    print("\n" + "=" * 92)
    print("1. DEGRADATION - train loss cuoi cung theo do sau")
    print("   (trong cung mot kien truc: loss TANG theo do sau = degradation)")
    print("=" * 92)
    print(f"{'Do sau':<9}{'Tham so':>12}{'TinyPlain train loss':>26}"
          f"{'TinyResidual train loss':>28}")
    for d in do_saus:
        p, r = bang.get((d, "plain")), bang.get((d, "residual"))
        ps = ghi(*p["train_loss"], 5) if p else "—"
        rs = ghi(*r["train_loss"], 5) if r else "—"
        tham = f"{(p or r)['params']:,}" if (p or r) else "—"
        print(f"D = {d:<5}{tham:>12}{ps:>26}{rs:>28}")

    for kt in ("plain", "residual"):
        co = [d for d in do_saus if (d, kt) in bang]
        if len(co) < 2:
            continue
        print(f"\n  {NHAN[kt]}: train loss khi tang do sau")
        truoc = None
        for d in co:
            v = bang[(d, kt)]["train_loss"][0]
            mui_ten = ""
            if truoc is not None:
                if v > truoc * 1.2:
                    mui_ten = f"  TANG {v / truoc:.2f} lan  <-- DEGRADATION"
                elif v > truoc:
                    mui_ten = f"  tang nhe {v / truoc:.2f} lan"
                else:
                    mui_ten = f"  giam {truoc / v:.2f} lan (toi uu tot hon)"
            print(f"    D = {d:<3} train loss {v:.5f}{mui_ten}")
            truoc = v

    # ---------------------------------------------- bang 2: do chinh xac
    print("\n" + "=" * 92)
    print("2. DO CHINH XAC tren val_dev theo do sau")
    print("=" * 92)
    print(f"{'Do sau':<9}{'TinyPlain top-1':>22}{'TinyResidual top-1':>24}"
          f"{'Chenh (R - P)':>16}{'n seed':>9}")
    for d in do_saus:
        p, r = bang.get((d, "plain")), bang.get((d, "residual"))
        ps = ghi(*p["dev_top1"], 2) if p else "—"
        rs = ghi(*r["dev_top1"], 2) if r else "—"
        ch = (f"{r['dev_top1'][0] - p['dev_top1'][0]:+.2f}"
              if (p and r) else "—")
        n = f"{p['n'] if p else 0}/{r['n'] if r else 0}"
        print(f"D = {d:<5}{ps:>22}{rs:>24}{ch:>16}{n:>9}")
    print("\n  LUU Y: do chinh xac test giam theo do sau KHONG phai degradation.")
    print("  Degradation phai doc o bang 1 (train loss). Test giam ma train loss")
    print("  van thap la QUA KHOP, mot van de hoan toan khac.")

    # ---------------------------------------------- bang 3: toc do hoi tu
    print("\n" + "=" * 92)
    print("3. TOC DO TOI UU - so epoch dau tien dat nguong train loss")
    print("=" * 92)
    for ng in NGUONG:
        print(f"\n  Nguong train loss < {ng}")
        print(f"  {'Do sau':<9}{'TinyPlain':>18}{'TinyResidual':>20}"
              f"{'Residual nhanh hon':>22}")
        for d in do_saus:
            p, r = bang.get((d, "plain")), bang.get((d, "residual"))
            pv = p[f"ep{ng}"] if p else (None, None, 0)
            rv = r[f"ep{ng}"] if r else (None, None, 0)
            ch = (f"{pv[0] - rv[0]:+.1f} epoch"
                  if (pv[0] is not None and rv[0] is not None) else "—")
            print(f"  D = {d:<5}{ghi(*pv, 1):>18}{ghi(*rv, 1):>20}{ch:>22}")

    print("\n  Loi the cua duong tat co NOI RONG theo do sau khong?")
    for ng in (1.0, 0.1):
        day = []
        for d in do_saus:
            p, r = bang.get((d, "plain")), bang.get((d, "residual"))
            if p and r and p[f"ep{ng}"][0] is not None and r[f"ep{ng}"][0] is not None:
                day.append((d, p[f"ep{ng}"][0] - r[f"ep{ng}"][0]))
        if len(day) >= 2:
            mo_ta = " -> ".join(f"D{d}: {v:+.1f}" for d, v in day)
            xu_huong = ("NOI RONG theo do sau" if day[-1][1] > day[0][1]
                        else "khong noi rong")
            print(f"    nguong < {ng}: {mo_ta}   => {xu_huong}")

    # ---------------------------------------------- thoi gian thuc
    print("\n" + "=" * 92)
    print("4. CHI PHI TINH TOAN (de khong ket luan nham ve 'nhanh hon')")
    print("=" * 92)
    print(f"{'Do sau':<9}{'Plain s/epoch':>16}{'Residual s/epoch':>19}"
          f"{'Residual cham hon':>20}")
    for d in do_saus:
        p, r = bang.get((d, "plain")), bang.get((d, "residual"))
        if not (p and r):
            continue
        pct = (r["giay"][0] / p["giay"][0] - 1) * 100
        print(f"D = {d:<5}{p['giay'][0]:>16.0f}{r['giay'][0]:>19.0f}{pct:>19.1f}%")
    print("\n  Quy nguong < 0,01 ra thoi gian thuc:")
    for d in do_saus:
        p, r = bang.get((d, "plain")), bang.get((d, "residual"))
        if not (p and r) or p["ep0.01"][0] is None or r["ep0.01"][0] is None:
            continue
        pm = p["ep0.01"][0] * p["giay"][0] / 60
        rm = r["ep0.01"][0] * r["giay"][0] / 60
        print(f"    D = {d:<3} plain {pm:6.1f} phut | residual {rm:6.1f} phut"
              f" | residual nhanh hon {100 * (pm - rm) / pm:+5.1f}%")

    # ---------------------------------------------- luu + ve
    goi = {f"D{d}_{kt}": {k: (v if not isinstance(v, tuple) else
                              {"tb": v[0], "sd": v[1], "n": v[2]})
                          for k, v in b.items()}
           for (d, kt), b in bang.items()}
    (out / "bang_do_sau.json").write_text(json.dumps(goi, indent=1))

    with (out / "bang_do_sau.csv").open("w", encoding="utf-8-sig") as f:
        f.write("do_sau,kien_truc,n_seed,tham_so,train_loss_cuoi,"
                "train_clean_top1,val_dev_top1_tot_nhat,giay_moi_epoch,"
                + ",".join(f"epoch_dat_{ng}" for ng in NGUONG) + "\n")
        for d in do_saus:
            for kt in ("plain", "residual"):
                b = bang.get((d, kt))
                if not b:
                    continue
                f.write(f"{d},{NHAN[kt]}-{d},{b['n']},{b['params']},"
                        f"{b['train_loss'][0]:.6f},"
                        f"{(b['train_clean_top1'][0] or 0):.2f},"
                        f"{b['dev_top1'][0]:.2f},{b['giay'][0]:.0f},"
                        + ",".join(
                            ("" if b[f'ep{ng}'][0] is None
                             else f"{b[f'ep{ng}'][0]:.1f}") for ng in NGUONG)
                        + "\n")

    ve_bieu_do(bang, do_saus, nhom, out)
    print(f"\nDa luu bang_do_sau.csv, bang_do_sau.json va cac hinh trong "
          f"{out.resolve()}")
    print("\nCHEN VAO BAO CAO: hinh_degradation.png la hinh QUAN TRONG NHAT "
          "cua ca phan Xuan.")


def ve_bieu_do(bang, do_saus, nhom, out):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except Exception as e:
        print(f"\nKhong ve duoc bieu do: {e}")
        return
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False})

    # --- hinh 1: degradation (train loss) + do chinh xac
    fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.2))
    for kt in ("plain", "residual"):
        xs = [d for d in do_saus if (d, kt) in bang]
        if not xs:
            continue
        ys = [bang[(d, kt)]["train_loss"][0] for d in xs]
        es = [bang[(d, kt)]["train_loss"][1] or 0 for d in xs]
        axs[0].errorbar(xs, ys, yerr=es, marker="o", capsize=4, lw=2,
                        color=MAU[kt], label=f"{NHAN[kt]}")
        ys = [bang[(d, kt)]["dev_top1"][0] for d in xs]
        es = [bang[(d, kt)]["dev_top1"][1] or 0 for d in xs]
        axs[1].errorbar(xs, ys, yerr=es, marker="o", capsize=4, lw=2,
                        color=MAU[kt], label=f"{NHAN[kt]}")
    axs[0].set_yscale("log")
    axs[0].set_xlabel("do sau D"); axs[0].set_ylabel("train loss cuoi (log)")
    axs[0].set_title("Degradation: train loss theo do sau\n"
                     "(duong di LEN = mang sau hon toi uu kem hon)", fontsize=10)
    axs[1].set_xlabel("do sau D"); axs[1].set_ylabel("val_dev top-1 (%)")
    axs[1].set_title("Do chinh xac theo do sau\n"
                     "(KHONG dung de ket luan degradation)", fontsize=10)
    for a in axs:
        a.set_xticks(do_saus); a.grid(color="#e4e3df", lw=0.6)
        a.set_axisbelow(True); a.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "hinh_degradation.png", dpi=170, bbox_inches="tight")
    plt.close(fig)

    # --- hinh 2: so epoch dat nguong theo do sau
    fig, axs = plt.subplots(1, len(NGUONG), figsize=(3.0 * len(NGUONG), 3.6),
                            sharey=True)
    axs = np.atleast_1d(axs)
    for ax, ng in zip(axs, NGUONG):
        x = np.arange(len(do_saus)); w = 0.36
        for k, kt in enumerate(("plain", "residual")):
            ys = [(bang[(d, kt)][f"ep{ng}"][0] if (d, kt) in bang and
                   bang[(d, kt)][f"ep{ng}"][0] is not None else 0)
                  for d in do_saus]
            ax.bar(x + (k - 0.5) * w, ys, w, color=MAU[kt], label=NHAN[kt])
        ax.set_xticks(x); ax.set_xticklabels([f"D{d}" for d in do_saus])
        ax.set_title(f"train loss < {ng}", fontsize=10)
        ax.grid(axis="y", color="#e4e3df", lw=0.6); ax.set_axisbelow(True)
    axs[0].set_ylabel("so epoch de dat nguong")
    axs[0].legend(frameon=False, fontsize=9)
    fig.suptitle("Toc do toi uu theo do sau (it epoch hon = nhanh hon)",
                 fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out / "hinh_toc_do_theo_do_sau.png", dpi=170, bbox_inches="tight")
    plt.close(fig)

    # --- hinh 3: duong hoc tung do sau
    fig, axs = plt.subplots(1, len(do_saus), figsize=(4.6 * len(do_saus), 3.8),
                            sharey=True)
    axs = np.atleast_1d(axs)
    for ax, d in zip(axs, do_saus):
        for kt in ("plain", "residual"):
            for i, (ten, c, h) in enumerate(nhom.get((d, kt), [])):
                ax.plot([r["epoch"] for r in h], [r["train_data_loss"] for r in h],
                        color=MAU[kt], alpha=0.8, lw=1.4,
                        label=NHAN[kt] if i == 0 else None)
        ax.set_yscale("log"); ax.set_xlabel("epoch")
        ax.set_title(f"D = {d}", fontsize=10)
        ax.grid(color="#e4e3df", lw=0.6); ax.set_axisbelow(True)
    axs[0].set_ylabel("train loss (log)")
    axs[0].legend(frameon=False, fontsize=9)
    fig.suptitle("Duong hoc tren tap train theo tung do sau", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out / "hinh_duong_hoc_do_sau.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
