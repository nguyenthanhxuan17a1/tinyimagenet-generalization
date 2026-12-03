"""Chuyen checkpoint TinyResidual-18 (best.pt) thanh weights.bin cho demo trinh duyet.

Chay:  python demo/xuat_trong_so.py <thu_muc_run>/abl_full_D18_seed17/best.pt demo/weights.bin

Script doc thang file .pt (dinh dang zip cua torch.save) bang mot unpickler chi
cho phep cac kieu du lieu can thiet, nen khong can cai PyTorch. BatchNorm duoc
gop vao conv dung truoc no:
    w' = w * gamma / sqrt(var + eps),   b' = beta - mean * gamma / sqrt(var + eps)
Thu tu ghi: stem (w, b), 8 khoi x 2 conv (w, b), fc (w, b); float32 little-endian.
"""
import collections
import pickle
import sys
import zipfile

import numpy as np

EPS = 1e-5  # eps mac dinh cua nn.BatchNorm2d, giong luc huan luyen


class _Kieu:
    def __init__(self, dtype):
        self.dtype = dtype


def doc_checkpoint(duong_dan):
    zf = zipfile.ZipFile(duong_dan)
    goc = zf.namelist()[0].split("/")[0]

    def dung_tensor(storage, offset, size, stride, *_):
        if not size:
            return storage[offset].copy()
        buoc = tuple(s * storage.itemsize for s in stride)
        return np.lib.stride_tricks.as_strided(storage[offset:], shape=tuple(size),
                                               strides=buoc).copy()

    def scalar(dtype, raw=None):
        return np.frombuffer(raw, dtype=dtype)[0] if raw is not None else dtype.type()

    cho_phep = {
        ("collections", "OrderedDict"): collections.OrderedDict,
        ("torch._utils", "_rebuild_tensor_v2"): dung_tensor,
        ("torch", "FloatStorage"): _Kieu(np.float32),
        ("torch", "LongStorage"): _Kieu(np.int64),
        ("numpy", "dtype"): np.dtype,
        ("numpy._core.multiarray", "scalar"): scalar,
        ("numpy.core.multiarray", "scalar"): scalar,
        ("_codecs", "encode"): lambda s, enc="utf-8": s.encode(enc),
        ("torch.torch_version", "TorchVersion"): str,
    }

    class Unpickler(pickle.Unpickler):
        def find_class(self, module, name):
            if (module, name) in cho_phep:
                return cho_phep[(module, name)]
            raise pickle.UnpicklingError(f"khong cho phep {module}.{name}")

        def persistent_load(self, pid):
            _, kieu, key, _, numel = pid
            arr = np.frombuffer(zf.read(f"{goc}/data/{key}"), dtype=kieu.dtype)
            assert arr.size == numel
            return arr

    with zf.open(f"{goc}/data.pkl") as f:
        return Unpickler(f).load()


def gop_bn(sd, ten_conv, ten_bn):
    g, b, m, v = (sd[f"{ten_bn}.{k}"].astype(np.float64)
                  for k in ("weight", "bias", "running_mean", "running_var"))
    s = g / np.sqrt(v + EPS)
    w = sd[ten_conv].astype(np.float64) * s[:, None, None, None]
    return w.astype(np.float32), (b - m * s).astype(np.float32)


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    ck = doc_checkpoint(sys.argv[1])
    sd = ck["model"]
    phan = list(gop_bn(sd, "stem.0.weight", "stem.1"))
    for i in range(8):  # TinyResidual-18: 4 tang x 2 khoi
        p = f"body.{i}.main"
        phan += gop_bn(sd, f"{p}.0.weight", f"{p}.1")
        phan += gop_bn(sd, f"{p}.3.weight", f"{p}.4")
    phan += [sd["fc.weight"].astype(np.float32), sd["fc.bias"].astype(np.float32)]
    buf = np.concatenate([x.ravel() for x in phan]).astype("<f4")
    buf.tofile(sys.argv[2])
    print(f"epoch {ck['epoch']}, val_dev top-1 {ck['dev']['top1']}: "
          f"ghi {buf.size:,} so ({buf.nbytes:,} byte) vao {sys.argv[2]}")


if __name__ == "__main__":
    main()
