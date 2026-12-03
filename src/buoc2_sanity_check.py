"""BUOC 2 - Nam kiem tra bat buoc truoc khi chay thi nghiem dai.

Chay:  python buoc2_sanity_check.py --root <duong_dan_toi_tiny-imagenet-200>

Nam kiem tra (Bai 22 trong tai lieu "Hieu bai tu con so 0"):
  1. Kich thuoc tensor dung chua
  2. Loss luc moi khoi tao co xap xi ln(200) = 5,298 khong
  3. So tham so co khop bang trong bao cao khong, Plain va Residual co giong nhau khong
  4. Mang co hoc thuoc duoc mot tap nho khong (kiem tra duong hoc)
  5. Anh va nhan co khop nhau khong

Ket qua luu vao <out>/sanity_check.json va <out>/anh_mau_nhan.png
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tiny_study as ts

OK = "[OK]   "
FAIL = "[LOI]  "
SO_THAM_SO_CHUAN = {10: 1233896, 18: 2802536, 34: 5331432}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", default="sanity_check")
    ap.add_argument("--depth", type=int, default=18)
    ap.add_argument("--buoc-overfit", type=int, default=250)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--buoc-do-thoi-gian", type=int, default=30)
    ap.add_argument("--khong-cache", action="store_true")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    kq = {"torch": torch.__version__, "device": str(device), "dat": [], "truot": []}

    def dat(msg):
        print(OK + msg)
        kq["dat"].append(msg)

    def truot(msg):
        print(FAIL + msg)
        kq["truot"].append(msg)

    print("=" * 72)
    print("BUOC 2 - SANITY CHECK")
    print(f"PyTorch {torch.__version__} | thiet bi: {device}")
    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))
    print("=" * 72)

    ts.seed_all(17)
    train, dev, holdout, mapping = ts.make_splits(args.root, 2026)
    print(f"\nTap du lieu: train_fit {len(train)} | val_dev {len(dev)} | eval_holdout {len(holdout)}")
    if not args.khong_cache:
        print("\nNap anh vao RAM (chi lam mot lan, giup moi epoch nhanh hon nhieu)...")
        ts.nap_anh_vao_ram(train + dev)

    # ------------------------------------------------- 3. so tham so (lam truoc, nhanh)
    print("\n--- Kiem tra 3: so tham so va trong so khoi tao ---")
    for d, chuan in SO_THAM_SO_CHUAN.items():
        ts.seed_all(17)
        a = ts.TinyNet(d, skip=False).eval()
        ts.seed_all(17)
        b = ts.TinyNet(d, skip=True).eval()
        na = sum(p.numel() for p in a.parameters())
        nb = sum(p.numel() for p in b.parameters())
        if na == nb == chuan:
            dat(f"D={d}: Plain va Residual deu co {na:,} tham so (dung bang bao cao)")
        else:
            truot(f"D={d}: Plain {na:,} / Residual {nb:,}, bang bao cao ghi {chuan:,}")
        giong = all(torch.equal(v, b.state_dict()[k]) for k, v in a.state_dict().items())
        if giong:
            dat(f"D={d}: cung seed thi Plain va Residual co trong so khoi tao GIONG HET")
        else:
            truot(f"D={d}: trong so khoi tao khac nhau - so sanh se khong cong bang")

    # ------------------------------------------------- 1. kich thuoc tensor
    print("\n--- Kiem tra 1: kich thuoc tensor ---")
    loader = ts.make_loader(train, False, True, 128, args.workers, 1234)
    x, y, paths = next(iter(loader))
    if tuple(x.shape) == (128, 3, 64, 64):
        dat(f"mot lo anh co kich thuoc {tuple(x.shape)} (B x C x H x W)")
    else:
        truot(f"lo anh co kich thuoc {tuple(x.shape)}, can (128, 3, 64, 64)")
    if y.min().item() >= 0 and y.max().item() <= 199 and y.dtype == torch.long:
        dat(f"nhan nam trong [0, 199], kieu {y.dtype} - dung cho CrossEntropyLoss")
    else:
        truot(f"nhan tu {y.min().item()} den {y.max().item()}, kieu {y.dtype}")
    print(f"        gia tri pixel sau chuan hoa: tu {x.min():.3f} den {x.max():.3f} "
          "(dung quy uoc mean=std=0,5 nen nam trong [-1, 1])")

    ts.seed_all(17)
    model = ts.TinyNet(args.depth, skip=True).to(device)
    with torch.no_grad():
        z = model(x.to(device))
    if tuple(z.shape) == (128, 200):
        dat(f"logits co kich thuoc {tuple(z.shape)} - dung 200 lop")
    else:
        truot(f"logits co kich thuoc {tuple(z.shape)}, can (128, 200)")

    # ------------------------------------------------- 2. loss ban dau
    print("\n--- Kiem tra 2: loss luc moi khoi tao ---")
    ky_vong = math.log(200)
    model.train()
    tong, n = 0.0, 0
    with torch.no_grad():
        for i, (xb, yb, _) in enumerate(loader):
            tong += F.cross_entropy(model(xb.to(device)), yb.to(device),
                                    reduction="sum").item()
            n += yb.numel()
            if i >= 4:
                break
    loss_dau = tong / n
    kq["loss_ban_dau"] = loss_dau
    print(f"        loss do duoc tren {n} anh: {loss_dau:.4f} | ky vong ln(200) = {ky_vong:.4f}")
    if abs(loss_dau - ky_vong) < 0.35:
        dat("loss ban dau xap xi ln(200) - mang dang doan gan nhu deu 200 lop, dung ky vong")
    else:
        truot("loss ban dau lech xa ln(200) - thuong do sai anh xa nhan hoac sai tien xu ly")

    # ------------------------------------------------- 5. anh va nhan
    print("\n--- Kiem tra 5: anh co khop nhan khong ---")
    words = {}
    wp = Path(args.root) / "words.txt"
    if wp.exists():
        for line in wp.read_text(encoding="utf8").splitlines():
            if "\t" in line:
                k, v = line.split("\t", 1)
                words[k] = v.split(",")[0]
    idx_to_wnid = {v: k for k, v in mapping.items()}
    print("        5 anh dau cua lo, kiem tra bang mat xem ten lop co hop ly khong:")
    bang = []
    for i in range(5):
        wnid = idx_to_wnid[int(y[i])]
        bang.append({"anh": Path(paths[i]).name, "nhan_so": int(y[i]),
                     "wnid": wnid, "ten_lop": words.get(wnid, "")})
        print(f"        - {Path(paths[i]).name:28s} nhan {int(y[i]):3d}  {wnid}  {words.get(wnid, '')}")
    kq["anh_mau"] = bang
    thu_muc_khop = all(idx_to_wnid[int(y[i])] in paths[i] for i in range(len(y)))
    if thu_muc_khop:
        dat("ten thu muc cua moi anh trong lo deu khop voi nhan - anh xa nhan dung")
    else:
        truot("co anh ma thu muc khong khop nhan - kiem tra lai class_to_idx")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from PIL import Image
        fig, axs = plt.subplots(1, 8, figsize=(14, 2.4))
        for i, ax in enumerate(axs):
            ax.imshow(Image.open(paths[i]).convert("RGB"))
            wnid = idx_to_wnid[int(y[i])]
            ax.set_title(f"{int(y[i])}\n{words.get(wnid, wnid)[:14]}", fontsize=8)
            ax.set_xticks([])
            ax.set_yticks([])
        fig.suptitle("Kiem tra 5: anh va nhan tuong ung", fontsize=10)
        fig.tight_layout()
        fig.savefig(out / "anh_mau_nhan.png", dpi=140)
        plt.close(fig)
        print(f"        da luu anh minh hoa: {out / 'anh_mau_nhan.png'} (dua vao bao cao)")
    except Exception as e:
        print(f"        (khong ve duoc anh minh hoa: {e})")

    # ------------------------------------------------- 4. hoc thuoc tap nho
    print(f"\n--- Kiem tra 4: hoc thuoc 128 anh trong {args.buoc_overfit} buoc ---")
    print("        (tat augmentation, khong weight decay - mang du suc thi loss phai ve gan 0)")
    ts.seed_all(17)
    nho = train[:128]
    loader_nho = ts.make_loader(nho, False, False, 128, 0, 99)
    xb, yb, _ = next(iter(loader_nho))
    xb, yb = xb.to(device), yb.to(device)
    ts.seed_all(17)
    m = ts.TinyNet(args.depth, skip=True).to(device)
    opt = torch.optim.SGD(m.parameters(), lr=0.05, momentum=0.9)
    crit = nn.CrossEntropyLoss()
    m.train()
    t0 = time.perf_counter()
    lich_su = []
    for buoc in range(1, args.buoc_overfit + 1):
        opt.zero_grad(set_to_none=True)
        loss = crit(m(xb), yb)
        loss.backward()
        opt.step()
        if buoc % max(1, args.buoc_overfit // 10) == 0 or buoc == 1:
            lich_su.append((buoc, loss.item()))
            print(f"        buoc {buoc:4d}: loss = {loss.item():.4f}")
    m.eval()
    with torch.no_grad():
        acc = (m(xb).argmax(1) == yb).float().mean().item() * 100
    kq["overfit_loss_cuoi"] = lich_su[-1][1]
    kq["overfit_accuracy"] = acc
    kq["giay_moi_buoc"] = (time.perf_counter() - t0) / args.buoc_overfit
    print(f"        accuracy tren chinh 128 anh do (che do eval): {acc:.1f}%")
    if lich_su[-1][1] < 0.5 and acc > 90:
        dat("mang hoc thuoc duoc tap nho - duong hoc (forward/backward/optimizer) chay dung")
    else:
        truot("mang KHONG hoc thuoc duoc tap nho - pipeline co loi, dung chay 100 epoch")

    # ------------------------------------------------- uoc luong thoi gian
    print("\n--- Uoc luong thoi gian mot epoch ---")
    ts.seed_all(17)
    m2 = ts.TinyNet(args.depth, skip=True).to(device)
    opt2 = torch.optim.SGD(m2.parameters(), lr=0.05, momentum=0.9)
    loader2 = ts.make_loader(train, False, True, 128, args.workers, 777)
    m2.train()
    n_do = args.buoc_do_thoi_gian
    it = iter(loader2)
    xb, yb, _ = next(it)
    for _ in range(3):  # lam nong
        opt2.zero_grad(set_to_none=True)
        crit(m2(xb.to(device)), yb.to(device)).backward()
        opt2.step()
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    dem = 0
    for xb, yb, _ in it:
        opt2.zero_grad(set_to_none=True)
        crit(m2(xb.to(device)), yb.to(device)).backward()
        opt2.step()
        dem += 1
        if dem >= n_do:
            break
    if device.type == "cuda":
        torch.cuda.synchronize()
    giay_moi_buoc = (time.perf_counter() - t0) / max(dem, 1)
    buoc_moi_epoch = math.ceil(len(train) / 128)
    phut = giay_moi_buoc * buoc_moi_epoch / 60
    kq["giay_moi_buoc_train"] = giay_moi_buoc
    kq["phut_moi_epoch_uoc_tinh"] = phut
    print(f"        {giay_moi_buoc*1000:.0f} ms/buoc x {buoc_moi_epoch} buoc "
          f"= ~{phut:.1f} phut/epoch (chua tinh thoi gian danh gia)")
    for ep in (100, 60):
        print(f"        => voi ngan sach {ep} epoch: mot run ~ {phut*ep/60:.1f} gio | "
              f"6 run baseline ~ {phut*ep*6/60:.1f} gio | ca nhom ~32 run ~ {phut*ep*32/60:.0f} gio")
    gio_moi_run = phut * 100 / 60
    if gio_moi_run > 2.0:
        print("        LUU Y: mot run da hon 2 gio. Commit cua Kaggle bi gioi han ~12 gio,")
        print("        nen chay toi da 2-3 run moi lan bang tham so --chi-chay cua buoc 4,")
        print("        hoac giam so epoch DONG DEU cho moi run cua ca nhom.")
    if device.type != "cuda":
        print("        CANH BAO: dang chay tren CPU, se rat cham. Hay dung GPU.")

    (out / "sanity_check.json").write_text(json.dumps(kq, indent=1, ensure_ascii=False))

    print("\n" + "=" * 72)
    if kq["truot"]:
        print(f"KET LUAN: {len(kq['truot'])} kiem tra KHONG DAT - phai sua truoc khi chay dai:")
        for m_ in kq["truot"]:
            print("  - " + m_)
    else:
        print("KET LUAN: CA 5 KIEM TRA DEU DAT. Co the sang buoc 3 (pilot learning rate).")
    print(f"File da luu trong: {out.resolve()}")
    print("=" * 72)


if __name__ == "__main__":
    main()
