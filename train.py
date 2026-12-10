"""S3 modelini eğitir. Sınıflar: 0 = gerçek, 1 = fiziksel saldırı, 2 = dijital saldırı.

İki kullanım:
  A) python train.py                  -> yalnızca '140k Real and Fake Faces' (gerçek / StyleGAN; sınıf 1 görülmez)
  B) python train.py --crops crops    -> make_subset.py çıktısı: real_ffhq + real_celeba (=0), physical (=1), digital (=2)
     "Gerçek" sınıf iki kaynaktan geldiği için model kaynağa bakarak karar veremez; saldırı izlerini öğrenmek zorunda kalır.

Önişleme, prototip.py'deki preprocess ve make_spectrum fonksiyonlarıdır (eğitim = çıkarım).
B'de kırpıklar zaten prototipteki yüz algılama + kırpma hattından geçmiştir.
"""
import argparse
import json
import os
import random
import time

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from model import FaceAttackNet
from prototip import SIZE, make_spectrum, preprocess

HERE = os.path.dirname(os.path.abspath(__file__))
EXT = (".jpg", ".jpeg", ".png")
LABEL = {"real": 0, "fake": 2}  # A kullanımı; 1 = fiziksel yok
CROP_LABEL = {"real_ffhq": 0, "real_celeba": 0, "real_own": 0, "physical": 1, "physical_own": 1, "digital": 2}
SRC_NAMES = ["real", "fake", "real_ffhq", "real_celeba", "physical", "digital", "real_own", "physical_own"]


def list_split(root, split, per_class):
    items = []
    for cls, lab in LABEL.items():
        d = os.path.join(root, split, cls)
        files = sorted(f for f in os.listdir(d) if f.lower().endswith(EXT))
        if per_class:
            random.Random(0).shuffle(files)
            files = files[:per_class]
        items += [(os.path.join(d, f), lab, cls) for f in files]
    return items


def list_crops(root, split, per_class):
    items = []
    for cls, lab in CROP_LABEL.items():
        d = os.path.join(root, split, cls)
        if not os.path.isdir(d):
            print(f'UYARI: {d} yok, bu kaynak atlanıyor')
            continue
        files = sorted(f for f in os.listdir(d) if f.lower().endswith(EXT))
        if per_class:
            random.Random(0).shuffle(files)
            files = files[:per_class]
        items += [(os.path.join(d, f), lab, cls) for f in files]
    return items


def degrade(face):
    """Alan kaymasına dayanıklılık: düşük çözünürlük, bulanıklık, gürültü, gama, renk kayması (etiketten bağımsız)."""
    if random.random() < 0.5:
        sc = random.uniform(0.35, 1.0)
        small = cv2.resize(face, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
        face = cv2.resize(small, (SIZE, SIZE), interpolation=random.choice([cv2.INTER_LINEAR, cv2.INTER_CUBIC]))
    if random.random() < 0.3:
        face = cv2.GaussianBlur(face, (0, 0), random.uniform(0.3, 1.5))
    if random.random() < 0.3:
        face = np.clip(face.astype(np.float32) + np.random.normal(0, random.uniform(2, 8), face.shape), 0, 255).astype(np.uint8)
    if random.random() < 0.3:
        face = (255 * (face / 255.0) ** random.uniform(0.7, 1.4)).astype(np.uint8)
    if random.random() < 0.3:
        face = np.clip(face.astype(np.float32) * np.random.uniform(0.92, 1.08, 3), 0, 255).astype(np.uint8)
    return face


class Faces(Dataset):
    def __init__(self, items, crop, train, strong=True):
        self.items, self.crop, self.train, self.strong = items, crop, train, strong

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, lab, cls = self.items[i]
        img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)  # cv2.imread Türkçe karakterli yollarda çalışmaz
        if img is None:
            raise RuntimeError(f"Okunamadı: {path}")
        h, w = img.shape[:2]
        m = min(h, w)
        side, cx, cy = m * self.crop, w / 2, h / 2
        if self.train:  # hafif ölçek ve konum oynatma
            side = min(side * random.uniform(0.92, 1.08), m)
            cx += random.uniform(-0.03, 0.03) * w
            cy += random.uniform(-0.03, 0.03) * h
        x0 = int(np.clip(cx - side / 2, 0, w - side))
        y0 = int(np.clip(cy - side / 2, 0, h - side))
        img = img[y0:y0 + int(side), x0:x0 + int(side)]
        face = cv2.resize(img, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
        if self.train:
            if random.random() < 0.5:
                face = cv2.flip(face, 1)
            if self.strong:
                face = degrade(face)
            face = cv2.convertScaleAbs(face, alpha=random.uniform(0.85, 1.15), beta=random.uniform(-15, 15))
            if random.random() < 0.5:  # webcam / sıkıştırma dayanıklılığı
                q = random.randint(50, 95)
                face = cv2.imdecode(cv2.imencode(".jpg", face, [cv2.IMWRITE_JPEG_QUALITY, q])[1], 1)
        return torch.from_numpy(preprocess(face)[0]), torch.from_numpy(make_spectrum(face)[0]), lab, SRC_NAMES.index(cls)


@torch.no_grad()
def predict(model, loader, device):
    """Döndürür: saldırı skoru (p1+p2), ikili etiket (1=saldırı), gerçek sınıf, kaynak, tahmin edilen saldırı türü (1/2)."""
    model.eval()
    sc, yb, lb, sr, ty = [], [], [], [], []
    for img, spec, lab, src in loader:
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            logits = model(img.to(device), spec.to(device))
        p = torch.softmax(logits.float(), 1)
        sc.append((p[:, 1] + p[:, 2]).cpu().numpy())
        yb.append((lab.numpy() != 0).astype(int))
        lb.append(lab.numpy())
        sr.append(src.numpy())
        ty.append(np.where((p[:, 2] > p[:, 1]).cpu().numpy(), 2, 1))
    return tuple(np.concatenate(x) for x in (sc, yb, lb, sr, ty))


def rates(scores, y, thr):
    apcer = float((scores[y == 1] < thr).mean())   # saldırı gerçek sanıldı
    bpcer = float((scores[y == 0] >= thr).mean())  # gerçek saldırı sanıldı
    return apcer, bpcer, (apcer + bpcer) / 2


def eer_threshold(scores, y):
    a, r = np.sort(scores[y == 1]), np.sort(scores[y == 0])
    cand = np.unique(scores)
    apcer = np.searchsorted(a, cand, "left") / len(a)
    bpcer = 1 - np.searchsorted(r, cand, "left") / len(r)
    k = int(np.argmin(np.abs(apcer - bpcer)))
    return float(cand[k]), float((apcer[k] + bpcer[k]) / 2)


def auc(scores, y):
    ranks = np.empty(len(scores))
    ranks[np.argsort(scores)] = np.arange(1, len(scores) + 1)
    na, nr = int((y == 1).sum()), int((y == 0).sum())
    return float((ranks[y == 1].sum() - na * (na + 1) / 2) / (na * nr))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(HERE, "data", "real_vs_fake", "real-vs-fake"))
    ap.add_argument("--crops", help="make_subset.py çıktı klasörü (3 sınıflı kullanım)")
    ap.add_argument("--out", default="s3.pth")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--subset", type=int, default=0, help="sınıf başına en çok bu kadar görüntü (0 = hepsi)")
    ap.add_argument("--crop", type=float, default=0.75, help="merkez kırpma oranı (prototip kırpma payı 0.2 ile yaklaşık uyumlu)")
    ap.add_argument("--lr", type=float, default=1e-3, help="frekans dalı ve başlık; omurga bunun 0.2 katı")
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--own-repeat", type=int, default=8, help="kendi çekimlerinizin eğitimde kaç kez tekrarlanacağı")
    ap.add_argument("--weak-aug", action="store_true", help="güçlü bozulma artırımını kapat")
    a = ap.parse_args()

    random.seed(0), np.random.seed(0), torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Cihaz:", device, torch.cuda.get_device_name(0) if device.type == "cuda" else "(UYARI: GPU yok, eğitim çok yavaş olur)")

    sub_val = max(a.subset // 4, 1) if a.subset else 0
    lister, root = (list_crops, a.crops) if a.crops else (list_split, a.data)
    a.crop = 1.0 if a.crops else a.crop  # kırpıklar zaten hazır; yalnızca hafif ölçek/konum oynatma
    sets = {"train": lister(root, "train", a.subset), "valid": lister(root, "valid", sub_val),
            "test": lister(root, "test", sub_val)}
    own = [it for it in sets["train"] if it[2].endswith("_own")]
    if own and a.own_repeat > 1:
        sets["train"] += own * (a.own_repeat - 1)
    print({k: len(v) for k, v in sets.items()}, "görüntü", f"(kendi çekimleriniz: {len(own)} x{a.own_repeat})" if own else "")
    mk = lambda split, train: DataLoader(Faces(sets[split], a.crop, train, not a.weak_aug), batch_size=a.batch, shuffle=train,
                                         num_workers=a.workers, pin_memory=device.type == "cuda",
                                         persistent_workers=a.workers > 0, drop_last=train)
    tr, va, te = mk("train", True), mk("valid", False), mk("test", False)

    model = FaceAttackNet(use_freq=True, pretrained=not a.no_pretrained).to(device)
    backbone = list(model.backbone.parameters())
    rest = list(model.freq.parameters()) + list(model.head.parameters())
    opt = torch.optim.AdamW([{"params": backbone, "lr": a.lr * 0.2}, {"params": rest, "lr": a.lr}], weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[a.lr * 0.2, a.lr], total_steps=a.epochs * len(tr))
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")
    ce = nn.CrossEntropyLoss()

    best = (9.0, 0.0)
    for ep in range(1, a.epochs + 1):
        model.train()
        t0, tot, n = time.time(), 0.0, 0
        for img, spec, lab, _ in tr:
            img, spec, lab = img.to(device), spec.to(device), lab.to(device)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                loss = ce(model(img, spec), lab)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot, n = tot + loss.item() * len(lab), n + len(lab)
        s, y, *_ = predict(model, va, device)
        thr, eer = eer_threshold(s, y)
        print(f"dönem {ep}/{a.epochs} | kayıp {tot / n:.4f} | doğrulama EER {eer * 100:.2f}% AUC {auc(s, y) * 100:.2f}% "
              f"| {time.time() - t0:.0f} sn")
        if (eer, -auc(s, y)) < (best[0], -best[1]) or ep == 1:
            best = (eer, auc(s, y))
            torch.save(model.state_dict(), a.out)

    model.load_state_dict(torch.load(a.out, map_location=device))
    s, y, *_ = predict(model, va, device)
    thr, eer = eer_threshold(s, y)
    ts, ty, tlab, tsrc, ttype = predict(model, te, device)
    apcer, bpcer, acer = rates(ts, ty, thr)
    res = {"esik": round(thr, 4), "dogrulama_EER_%": round(eer * 100, 3), "test_APCER_%": round(apcer * 100, 3),
           "test_BPCER_%": round(bpcer * 100, 3), "test_ACER_%": round(acer * 100, 3),
           "test_AUC_%": round(auc(ts, ty) * 100, 3), "kirpma_orani": a.crop, "alt_kume": a.subset}
    per = {}  # kaynak bazında hata: gerçeklerde yanlış alarm, saldırılarda kaçırma
    for k, name in enumerate(SRC_NAMES):
        m = tsrc == k
        if m.any():
            per[name] = round(float((ts[m] >= thr).mean() if name.startswith("real") else (ts[m] < thr).mean()) * 100, 2)
    res["kaynak_bazinda_hata_%"] = per
    att = tlab > 0
    if (tlab == 1).any() and (tlab == 2).any():
        res["saldiri_turu_dogrulugu_%"] = round(float((ttype[att] == tlab[att]).mean()) * 100, 2)
    json.dump(res, open("egitim_sonuc.json", "w"), indent=2)
    print("\nTest sonuçları (eşik doğrulama kümesinden):", json.dumps(res, indent=2))
    print(f"\nSıradaki komut:\n  python export_onnx.py --weights {a.out} --margin 0.2 --threshold {thr:.4f}")


if __name__ == "__main__":
    main()