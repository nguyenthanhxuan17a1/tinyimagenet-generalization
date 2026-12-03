from pathlib import Path
import csv
import json
import math
import random
import time
import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms as T
import torchvision


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def seed_worker(worker_id):
    value = torch.initial_seed() % (2 ** 32)
    np.random.seed(value)
    random.seed(value)


def make_splits(root, split_seed=2026):
    root = Path(root)
    classes = sorted((root / 'wnids.txt').read_text().split())
    assert len(classes) == len(set(classes)) == 200
    mapping = {name: i for i, name in enumerate(classes)}
    rng = np.random.default_rng(split_seed)
    train, dev, holdout = [], [], []
    for name in classes:
        paths = sorted((root / 'train' / name / 'images')
                       .glob('*.JPEG'))
        assert len(paths) == 500, (name, len(paths))
        order = rng.permutation(len(paths))
        for j, index in enumerate(order):
            row = (str(paths[index]), mapping[name])
            (dev if j < 50 else train).append(row)
    annotation = root / 'val' / 'val_annotations.txt'
    for line in annotation.read_text().splitlines():
        parts = line.split()
        path = root / 'val' / 'images' / parts[0]
        holdout.append((str(path), mapping[parts[1]]))
    holdout.sort()
    assert (len(train), len(dev), len(holdout)) == (
        90000, 10000, 10000)
    for rows in (train, dev, holdout):
        assert len({p for p, y in rows}) == len(rows)
        assert all(Path(p).is_file() for p, y in rows)
    assert not ({p for p, y in train} & {p for p, y in dev})
    return train, dev, holdout, mapping


# --- Bo nho dem anh trong RAM ---------------------------------------------
# Doc 100.000 file anh nho tu dia o moi epoch rat cham tren Kaggle/Colab, GPU
# phai ngoi cho du lieu. Ham duoi doc truoc toan bo anh vao MOT mang uint8
# (khoang 1,3 GB cho 110.000 anh 64x64) nen tu epoch 2 tro di khong con doc dia.
# Day chi la thay doi ve cach DOC anh; mo hinh, optimizer, phep bien doi va
# thu tu du lieu deu giu nguyen nen ket qua khong doi.
_CACHE_ARR = None
_CACHE_IDX = {}


def nap_anh_vao_ram(rows, threads=8, im_lang=False):
    """Doc truoc anh cua `rows` vao RAM. Goi TRUOC khi tao DataLoader."""
    global _CACHE_ARR, _CACHE_IDX
    paths = sorted({p for p, _ in rows} - set(_CACHE_IDX))
    if not paths:
        return
    t0 = time.perf_counter()
    moi = np.zeros((len(paths), 64, 64, 3), dtype=np.uint8)
    hong = []

    def doc(i):
        try:
            with Image.open(paths[i]) as im:
                a = np.asarray(im.convert('RGB'))
            if a.shape == (64, 64, 3):
                moi[i] = a
            else:
                hong.append(i)
        except Exception:
            hong.append(i)

    from multiprocessing.pool import ThreadPool
    with ThreadPool(threads) as pool:
        for _ in pool.imap_unordered(doc, range(len(paths)), chunksize=256):
            pass

    bo = set(hong)
    base = 0 if _CACHE_ARR is None else len(_CACHE_ARR)
    them = {p: base + i for i, p in enumerate(paths) if i not in bo}
    _CACHE_ARR = moi if _CACHE_ARR is None else np.concatenate([_CACHE_ARR, moi])
    _CACHE_IDX.update(them)
    if not im_lang:
        print(f'[cache] da nap {len(them)} anh vao RAM trong '
              f'{time.perf_counter() - t0:.0f}s '
              f'({_CACHE_ARR.nbytes / 1e9:.2f} GB)'
              + (f', {len(bo)} anh doc tu dia' if bo else ''))


class ImageRows(Dataset):
    def __init__(self, rows, transform):
        self.rows, self.transform = rows, transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        path, label = self.rows[index]
        i = _CACHE_IDX.get(path)
        if i is None:
            with Image.open(path) as image:
                x = self.transform(image.convert('RGB'))
        else:
            x = self.transform(Image.fromarray(_CACHE_ARR[i]))
        return x, label, path


def make_transform(aug=False):
    steps = []
    if aug:
        steps += [T.RandomCrop(64, padding=4),
                  T.RandomHorizontalFlip(p=0.5)]
    steps += [T.ToTensor(),
              T.Normalize((0.5,) * 3, (0.5,) * 3)]
    return T.Compose(steps)


def make_loader(rows, aug, shuffle, batch, workers, seed):
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        ImageRows(rows, make_transform(aug)),
        batch_size=batch, shuffle=shuffle,
        num_workers=workers, drop_last=False,
        pin_memory=torch.cuda.is_available(),
        worker_init_fn=seed_worker, generator=generator)


class Block(nn.Module):
    def __init__(self, cin, cout, stride, skip):
        super().__init__()
        self.skip, self.stride = skip, stride
        self.cout = cout
        self.main = nn.Sequential(
            nn.Conv2d(cin, cout, 3, stride, 1, bias=False),
            nn.BatchNorm2d(cout), nn.ReLU(),
            nn.Conv2d(cout, cout, 3, 1, 1, bias=False),
            nn.BatchNorm2d(cout))

    def forward(self, x):
        y = self.main(x)
        if self.skip:
            z = x[:, :, ::self.stride, ::self.stride]
            extra = self.cout - z.shape[1]
            if extra:
                zeros = z.new_zeros(
                    z.shape[0], extra, z.shape[2], z.shape[3])
                z = torch.cat((z, zeros), dim=1)
            y = y + z
        return F.relu(y)


class TinyNet(nn.Module):
    def __init__(self, depth=18, skip=True, dropout=0.0):
        super().__init__()
        layout = {10: [1, 1, 1, 1], 18: [2, 2, 2, 2],
                  34: [3, 4, 6, 3]}[depth]
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, 3, 1, 1, bias=False),
            nn.BatchNorm2d(32), nn.ReLU())
        blocks, cin = [], 32
        for stage, (cout, count) in enumerate(
                zip([32, 64, 128, 256], layout)):
            for index in range(count):
                stride = 2 if stage > 0 and index == 0 else 1
                blocks.append(Block(cin, cout, stride, skip))
                cin = cout
        self.body = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(256, 200)
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(
                    module.weight, mode='fan_out',
                    nonlinearity='relu')
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, std=0.01)
                nn.init.zeros_(module.bias)

    def forward(self, x):
        x = self.body(self.stem(x))
        x = self.pool(x).flatten(1)
        return self.fc(self.drop(x))


@torch.no_grad()
def evaluate(model, loader, device, prediction_file=None):
    model.eval()
    n, ce_sum, correct1, correct5 = 0, 0.0, 0, 0
    cm = np.zeros((200, 200), dtype=np.int64)
    records = []
    for x, y, paths in loader:
        x, y = x.to(device), y.to(device)
        z = model(x)
        top = z.topk(5, dim=1).indices
        pred = top[:, 0]
        n += y.numel()
        ce_sum += F.cross_entropy(z, y, reduction='sum').item()
        correct1 += (pred == y).sum().item()
        correct5 += (top == y[:, None]).any(dim=1).sum().item()
        yt, yp = y.cpu().numpy(), pred.cpu().numpy()
        np.add.at(cm, (yt, yp), 1)
        if prediction_file is not None:
            prob = z.softmax(dim=1)
            conf = prob.max(dim=1).values.cpu().tolist()
            ptrue = prob.gather(1, y[:, None])
            ptrue = ptrue[:, 0].cpu().tolist()
            for i, path in enumerate(paths):
                records.append([
                    path, int(yt[i]), int(yp[i]), conf[i],
                    ptrue[i], json.dumps(top[i].cpu().tolist())])
    denominator = cm.sum(axis=0) + cm.sum(axis=1)
    f1 = np.divide(2 * cm.diagonal(), denominator,
                   out=np.zeros(200), where=denominator > 0)
    if prediction_file is not None:
        with open(prediction_file, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['path', 'true', 'pred', 'confidence',
                             'p_true', 'top5'])
            writer.writerows(records)
    return dict(ce=ce_sum / n, top1=100 * correct1 / n,
                top5=100 * correct5 / n, macro_f1=100 * f1.mean())


def run(root, out, depth=18, skip=True, aug=False,
        wd=0.0, dropout=0.0, smooth=0.0, seed=17,
        split_seed=2026, epochs=100, batch=128,
        lr=0.05, workers=0, cache=True):
    config = dict(root=str(root), out=str(out), depth=depth,
                  skip=skip, aug=aug, wd=wd, dropout=dropout,
                  smooth=smooth, seed=seed, split_seed=split_seed,
                  epochs=epochs, batch=batch, lr=lr,
                  workers=workers, torch=torch.__version__,
                  torchvision=torchvision.__version__)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    seed_all(seed)
    train, dev, holdout, mapping = make_splits(root, split_seed)
    if cache:
        nap_anh_vao_ram(train + dev)
    (out / 'config.json').write_text(json.dumps(config, indent=2))
    (out / 'class_to_idx.json').write_text(json.dumps(mapping))
    with (out / 'split_manifest.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['split', 'path', 'label'])
        for name, rows in [('train_fit', train), ('val_dev', dev),
                           ('eval_holdout', holdout)]:
            writer.writerows((name, p, y) for p, y in rows)
    train_loader = make_loader(
        train, aug, True, batch, workers, seed + 1000)
    clean_loader = make_loader(
        train, False, False, batch, workers, seed + 2000)
    dev_loader = make_loader(
        dev, False, False, batch, workers, seed + 3000)
    device = torch.device('cuda' if torch.cuda.is_available()
                          else 'cpu')
    model = TinyNet(depth, skip, dropout).to(device)
    config['parameters'] = sum(p.numel() for p in model.parameters())
    config['device'] = str(device)
    (out / 'config.json').write_text(json.dumps(config, indent=2))
    decay, no_decay = [], []
    for p in model.parameters():
        (decay if p.ndim > 1 else no_decay).append(p)
    optimizer = torch.optim.SGD(
        [{'params': decay, 'weight_decay': wd},
         {'params': no_decay, 'weight_decay': 0.0}],
        lr=lr, momentum=0.9)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss(label_smoothing=smooth)
    best_key = (-1.0, -float('inf'))
    history = []
    for epoch in range(1, epochs + 1):
        started = time.perf_counter()
        current_lr = optimizer.param_groups[0]['lr']
        model.train()
        loss_sum, count = 0.0, 0
        for x, y, paths in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x), y)
            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite training loss')
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * y.numel()
            count += y.numel()
        val = evaluate(model, dev_loader, device)
        row = dict(epoch=epoch, lr=current_lr,
                   train_data_loss=loss_sum / count,
                   **{'dev_' + k: v for k, v in val.items()})
        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            clean = evaluate(model, clean_loader, device)
            row.update({'train_clean_' + k: v
                        for k, v in clean.items()})
        key = (val['top1'], -val['ce'])
        if key > best_key:
            best_key = key
            torch.save(dict(model=model.state_dict(),
                            config=config, epoch=epoch,
                            dev=val, mapping=mapping),
                       out / 'best.pt')
        scheduler.step()
        row['seconds_including_eval'] = time.perf_counter() - started
        history.append(row)
        (out / 'history.json').write_text(json.dumps(history, indent=2))
        print(row)
    torch.save(dict(model=model.state_dict(), config=config,
                    epoch=epochs, mapping=mapping), out / 'last.pt')
    return out


def evaluate_locked_holdout(root, run_dir, workers=0):
    # Only use after the experimental design has been locked.
    run_dir = Path(run_dir)
    # Load only a checkpoint you produced and trust.
    state = torch.load(run_dir / 'best.pt', map_location='cpu',
                       weights_only=False)
    cfg = state['config']
    train, dev, holdout, mapping = make_splits(root, cfg['split_seed'])
    assert mapping == state['mapping']
    model = TinyNet(cfg['depth'], cfg['skip'], cfg['dropout'])
    model.load_state_dict(state['model'])
    device = torch.device('cuda' if torch.cuda.is_available()
                          else 'cpu')
    model.to(device)
    nap_anh_vao_ram(holdout)
    loader = make_loader(holdout, False, False,
                         cfg['batch'], workers, 9090)
    metrics = evaluate(model, loader, device,
                       run_dir / 'holdout_predictions.csv')
    (run_dir / 'holdout_metrics.json').write_text(
        json.dumps(metrics, indent=2))
    return metrics
