"""BUOC 1 - Kiem tra chat luong du lieu Tiny ImageNet truoc khi chia tap.

Chay:  python buoc1_kiem_tra_du_lieu.py --root <duong_dan_toi_tiny-imagenet-200>

Script tra loi cac cau hoi thay co the hoi:
  - Co dung 200 lop, 500 anh train / lop, 50 anh val / lop khong?
  - Co anh nao hong, sai kich thuoc, hoac khong phai RGB khong?
  - Co anh trung lap giua cac tap khong?
  - Mean/std thuc te cua tap train_fit la bao nhieu?

Ket qua luu vao <out>/bao_cao_du_lieu.json va <out>/thong_ke_lop.csv
"""
import argparse
import csv
import hashlib
import json
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image

OK = "[OK]   "
WARN = "[CANH BAO] "
FAIL = "[LOI]  "


def doc_mot_anh(path):
    """Mo mot anh, tra ve (path, mode, size, hash, tong, tong_binh_phuong, so_pixel)."""
    try:
        with Image.open(path) as im:
            mode, size = im.mode, im.size
            arr = np.asarray(im.convert("RGB"), dtype=np.float64) / 255.0
        h = hashlib.md5(Path(path).read_bytes()).hexdigest()
        return (path, mode, size, h,
                arr.sum(axis=(0, 1)), (arr ** 2).sum(axis=(0, 1)), arr.shape[0] * arr.shape[1])
    except Exception as e:  # anh hong
        return (path, "ERROR:" + type(e).__name__, (0, 0), "", None, None, 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="thu muc chua train/, val/, wnids.txt")
    ap.add_argument("--out", default="kiem_tra_du_lieu")
    ap.add_argument("--split-seed", type=int, default=2026)
    ap.add_argument("--workers", type=int, default=0, help="0 = tu chon theo so CPU")
    args = ap.parse_args()

    root = Path(args.root)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    bao_cao = {"root": str(root), "loi": [], "canh_bao": []}

    def loi(msg):
        print(FAIL + msg)
        bao_cao["loi"].append(msg)

    def canh_bao(msg):
        print(WARN + msg)
        bao_cao["canh_bao"].append(msg)

    print("=" * 72)
    print("BUOC 1 - KIEM TRA DU LIEU TINY IMAGENET")
    print("=" * 72)

    # ---------------------------------------------------------------- 1. cau truc
    print("\n--- 1. Cau truc thu muc ---")
    for ten in ["train", "val", "wnids.txt", "words.txt"]:
        p = root / ten
        if p.exists():
            print(OK + f"co {ten}")
        else:
            loi(f"THIEU {ten} - kiem tra lai duong dan --root")
    if not (root / "wnids.txt").exists():
        print("\nDung lai: khong tim thay wnids.txt trong", root)
        return
    if (root / "test").exists():
        print(OK + "co test (khong co nhan, khong dung de cham diem)")

    # ---------------------------------------------------------------- 2. danh sach lop
    print("\n--- 2. Danh sach lop ---")
    classes = sorted((root / "wnids.txt").read_text().split())
    bao_cao["so_lop"] = len(classes)
    if len(classes) == 200 and len(set(classes)) == 200:
        print(OK + "200 lop, khong trung ten")
    else:
        loi(f"wnids.txt co {len(classes)} dong, {len(set(classes))} ten khac nhau (can 200/200)")
    mapping = {name: i for i, name in enumerate(classes)}
    (out / "class_to_idx.json").write_text(json.dumps(mapping, indent=1))
    print(OK + f"da luu class_to_idx.json (vi du: {classes[0]} -> 0, {classes[-1]} -> 199)")

    words = {}
    if (root / "words.txt").exists():
        for line in (root / "words.txt").read_text(encoding="utf8").splitlines():
            if "\t" in line:
                k, v = line.split("\t", 1)
                words[k] = v
        thieu = [c for c in classes if c not in words]
        if thieu:
            canh_bao(f"{len(thieu)} wnid khong co trong words.txt")
        else:
            print(OK + "moi wnid deu co ten mo ta trong words.txt")
            print("        vi du: " + ", ".join(f"{c}={words[c].split(',')[0]}" for c in classes[:3]))

    # ---------------------------------------------------------------- 3. dem anh
    print("\n--- 3. Dem anh moi lop (train) ---")
    train_rows, dem_lop = [], {}
    for name in classes:
        paths = sorted((root / "train" / name / "images").glob("*.JPEG"))
        dem_lop[name] = len(paths)
        train_rows += [(str(p), mapping[name]) for p in paths]
    sai = {k: v for k, v in dem_lop.items() if v != 500}
    if not sai:
        print(OK + f"moi lop deu co dung 500 anh, tong {len(train_rows)} anh train")
    else:
        loi(f"{len(sai)} lop khong co 500 anh, vi du: {list(sai.items())[:5]}")
    bao_cao["so_anh_train"] = len(train_rows)

    print("\n--- 4. Tap validation chinh thuc ---")
    ann = root / "val" / "val_annotations.txt"
    val_rows = []
    if not ann.exists():
        loi("thieu val/val_annotations.txt")
    else:
        dem_val = Counter()
        for line in ann.read_text().splitlines():
            parts = line.split()
            if len(parts) < 2:
                continue
            p = root / "val" / "images" / parts[0]
            if parts[1] not in mapping:
                loi(f"val_annotations.txt co wnid la: {parts[1]}")
                continue
            val_rows.append((str(p), mapping[parts[1]]))
            dem_val[parts[1]] += 1
        val_rows.sort()
        bao_cao["so_anh_val"] = len(val_rows)
        if len(val_rows) == 10000:
            print(OK + "10.000 anh validation co nhan")
        else:
            loi(f"co {len(val_rows)} anh validation (can 10.000)")
        sai_val = {k: v for k, v in dem_val.items() if v != 50}
        if not sai_val and len(dem_val) == 200:
            print(OK + "moi lop deu co dung 50 anh validation")
        else:
            loi(f"so anh val moi lop khong deu: {list(sai_val.items())[:5]}")
        thieu_file = [p for p, _ in val_rows[:200] if not Path(p).is_file()]
        if thieu_file:
            loi(f"mot so file val khong ton tai, vi du {thieu_file[:3]}")

    if (root / "test" / "images").exists():
        n_test = len(list((root / "test" / "images").glob("*.JPEG")))
        print(OK + f"test/images co {n_test} anh - KHONG co nhan nen khong dung de cham diem")
        bao_cao["so_anh_test"] = n_test

    # ---------------------------------------------------------------- 5. mo tung anh
    print("\n--- 5. Mo tung anh, kiem tra kich thuoc va kenh mau ---")
    print("        (doc toan bo anh, mat vai phut)")
    tat_ca = [p for p, _ in train_rows] + [p for p, _ in val_rows]
    import os
    nw = args.workers or max(1, (os.cpu_count() or 2))
    with Pool(nw) as pool:
        ket_qua = pool.map(doc_mot_anh, tat_ca, chunksize=200)

    hong = [r for r in ket_qua if r[1].startswith("ERROR")]
    if hong:
        loi(f"{len(hong)} anh khong mo duoc, vi du: {[h[0] for h in hong[:3]]}")
    else:
        print(OK + "moi anh deu mo duoc")

    kich_thuoc = Counter(r[2] for r in ket_qua if not r[1].startswith("ERROR"))
    if list(kich_thuoc) == [(64, 64)]:
        print(OK + "moi anh deu 64 x 64")
    else:
        canh_bao(f"co nhieu kich thuoc khac nhau: {dict(kich_thuoc)}")
    bao_cao["kich_thuoc"] = {str(k): v for k, v in kich_thuoc.items()}

    kenh = Counter(r[1] for r in ket_qua if not r[1].startswith("ERROR"))
    bao_cao["kenh_mau"] = dict(kenh)
    print(f"        che do mau: {dict(kenh)}")
    n_khac_rgb = sum(v for k, v in kenh.items() if k != "RGB")
    if n_khac_rgb:
        print(OK + f"{n_khac_rgb} anh khong phai RGB (thuong la anh xam L) - "
                   "ma huan luyen da goi .convert('RGB') nen van dung duoc")
        print("        => ghi con so nay vao bao cao, day la dac diem that cua bo du lieu")

    # ---------------------------------------------------------------- 6. trung lap
    print("\n--- 6. Kiem tra anh trung lap (theo hash noi dung file) ---")
    hash_train = {}
    for r in ket_qua[:len(train_rows)]:
        if r[3]:
            hash_train.setdefault(r[3], []).append(r[0])
    trung_trong_train = {h: v for h, v in hash_train.items() if len(v) > 1}
    hash_val = {}
    for r in ket_qua[len(train_rows):]:
        if r[3]:
            hash_val.setdefault(r[3], []).append(r[0])
    giao_nhau = set(hash_train) & set(hash_val)
    bao_cao["so_cap_trung_trong_train"] = len(trung_trong_train)
    bao_cao["so_anh_trung_giua_train_va_val"] = len(giao_nhau)
    if trung_trong_train:
        canh_bao(f"{len(trung_trong_train)} nhom anh trung byte trong train, "
                 f"vi du {list(trung_trong_train.values())[0][:2]}")
    else:
        print(OK + "khong co anh trung byte trong train")
    if giao_nhau:
        canh_bao(f"{len(giao_nhau)} anh xuat hien o CA train lan val - ghi ro trong bao cao")
    else:
        print(OK + "khong co anh nao vua o train vua o val (khong bi leakage byte)")

    # ---------------------------------------------------------------- 7. chia tap
    print("\n--- 7. Chia tap (giong ham make_splits trong tiny_study.py) ---")
    rng = np.random.default_rng(args.split_seed)
    train_fit, val_dev = [], []
    for name in classes:
        paths = sorted((root / "train" / name / "images").glob("*.JPEG"))
        order = rng.permutation(len(paths))
        for j, index in enumerate(order):
            (val_dev if j < 50 else train_fit).append((str(paths[index]), mapping[name]))
    print(OK + f"train_fit {len(train_fit)} anh | val_dev {len(val_dev)} anh | "
               f"eval_holdout {len(val_rows)} anh")
    if {p for p, _ in train_fit} & {p for p, _ in val_dev}:
        loi("train_fit va val_dev bi chong nhau")
    else:
        print(OK + "train_fit va val_dev khong chong nhau")

    with (out / "split_manifest.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["split", "path", "label"])
        for ten, rows in [("train_fit", train_fit), ("val_dev", val_dev),
                          ("eval_holdout", val_rows)]:
            w.writerows((ten, p, y) for p, y in rows)
    print(OK + "da luu split_manifest.csv - GUI FILE NAY CHO CA NHOM")

    # ---------------------------------------------------------------- 8. mean/std
    print("\n--- 8. Mean/std that cua train_fit (chi tinh tren train_fit) ---")
    tap_train_fit = {p for p, _ in train_fit}
    tong = np.zeros(3)
    tong_bp = np.zeros(3)
    n_pixel = 0
    for r in ket_qua[:len(train_rows)]:
        if r[4] is not None and r[0] in tap_train_fit:
            tong += r[4]
            tong_bp += r[5]
            n_pixel += r[6]
    if n_pixel:
        mean = tong / n_pixel
        std = np.sqrt(np.maximum(tong_bp / n_pixel - mean ** 2, 0))
        bao_cao["mean_train_fit"] = [round(v, 4) for v in mean]
        bao_cao["std_train_fit"] = [round(v, 4) for v in std]
        print(OK + f"mean = {np.round(mean, 4).tolist()}")
        print(OK + f"std  = {np.round(std, 4).tolist()}")
        print("        Ma hien dung hang so (0,5; 0,5; 0,5). Hai cach deu duoc, nhung")
        print("        da chon cach nao thi moi run cua ca nhom phai dung giong nhau.")

    # ---------------------------------------------------------------- bang thong ke lop
    with (out / "thong_ke_lop.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["wnid", "chi_so_lop", "ten_mo_ta", "so_anh_train", "train_fit", "val_dev"])
        c_fit = Counter(y for _, y in train_fit)
        c_dev = Counter(y for _, y in val_dev)
        for name in classes:
            i = mapping[name]
            w.writerow([name, i, words.get(name, ""), dem_lop[name], c_fit[i], c_dev[i]])

    (out / "bao_cao_du_lieu.json").write_text(json.dumps(bao_cao, indent=1, ensure_ascii=False))

    print("\n" + "=" * 72)
    if bao_cao["loi"]:
        print(f"KET LUAN: CO {len(bao_cao['loi'])} LOI - phai sua truoc khi chay thi nghiem")
        for m in bao_cao["loi"]:
            print("  - " + m)
    else:
        print("KET LUAN: DU LIEU DAT YEU CAU, co the sang buoc 2 (sanity check).")
    if bao_cao["canh_bao"]:
        print(f"Co {len(bao_cao['canh_bao'])} canh bao - khong chan duoc, nhung nen ghi vao bao cao.")
    print(f"File da luu trong: {out.resolve()}")
    print("=" * 72)


if __name__ == "__main__":
    main()
