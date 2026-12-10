"""CelebA-Spoof ve 140k veri setinden, prototip.py ile AYNI yüz algılama + kare kırpma hattıyla
224x224 yüz kırpığı altkümesi üretir. Her iki kaynağın kırpma ölçeği aynı olur (kaynak yanlılığı azalır).

Çıktı: <out>/<train|valid|test>/<real_ffhq|real_celeba|physical|digital>/000001.jpg ...

Kaggle Notebook'ta (CelebA-Spoof veri setini girdi olarak ekleyip; hazır .ipynb ile de olur):
    !python make_subset.py --src celeba --root /kaggle/input --out /kaggle/working/crops --zip
Kendi çekimleriniz (topla.py çıktısı: own/real ve own/physical):
    python make_subset.py --src own --root own --out crops
Bilgisayarınızda (140k veri seti):
    python make_subset.py --src ffhq --root data/real_vs_fake/real-vs-fake --out crops

Not: detect_face ve square_crop, prototip.py'dekilerle aynı olmalıdır (Kaggle'da prototip.py yok, bu yüzden kopyalandı).
"""
import argparse
import multiprocessing as mp
import os
import random
import shutil

import cv2
import numpy as np

cv2.setNumThreads(1)  # paralel çalışırken iş parçacığı çakışmasın
SIZE, MARGIN, DET_MAX_SIDE = 224, 0.2, 640
EXT = (".jpg", ".jpeg", ".png")
CASCADE = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
assert not CASCADE.empty(), "Haar cascade yüklenemedi (opencv-python<5 gerekir)"


def read(path):  # Türkçe karakterli yollar için imread yerine imdecode
    return cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)


def detect_face(bgr):
    h, w = bgr.shape[:2]
    s = min(1.0, DET_MAX_SIDE / max(h, w))
    small = cv2.resize(bgr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else bgr
    faces = CASCADE.detectMultiScale(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), scaleFactor=1.1,
                                     minNeighbors=5, minSize=(80, 80))
    if len(faces) == 0:
        return None
    x, y, fw, fh = max(faces, key=lambda f: f[2] * f[3])
    return x / s, y / s, fw / s, fh / s


def square_crop(bgr, box, margin=MARGIN):
    x, y, w, h = box
    cx, cy = x + w / 2, y + h / 2
    side = max(w, h) * (1 + 2 * margin)
    x0, y0 = int(round(cx - side / 2)), int(round(cy - side / 2))
    x1, y1 = x0 + int(round(side)), y0 + int(round(side))
    H, W = bgr.shape[:2]
    pl, pt, pr, pb = max(-x0, 0), max(-y0, 0), max(x1 - W, 0), max(y1 - H, 0)
    if pl or pt or pr or pb:
        bgr = cv2.copyMakeBorder(bgr, pt, pb, pl, pr, cv2.BORDER_CONSTANT, value=0)
        x0, x1, y0, y1 = x0 + pl, x1 + pl, y0 + pt, y1 + pt
    return cv2.resize(bgr[y0:y1, x0:x1], (SIZE, SIZE), interpolation=cv2.INTER_AREA)


def crop_file(path):
    img = read(path)
    if img is None:
        return None
    box = detect_face(img)
    return None if box is None else square_crop(img, box)


def emit(candidates, n, out_dir, tag, workers):
    """Adaylardan n başarılı kırpık üretir (yüz bulunamayanlar atlanır); birden çok çekirdek kullanır."""
    os.makedirs(out_dir, exist_ok=True)
    ok = tried = 0
    with mp.Pool(workers) as pool:  # with bloğundan çıkınca bekleyen işler iptal edilir
        for face in pool.imap(crop_file, candidates, chunksize=4):
            tried += 1
            if face is not None:
                ok += 1
                cv2.imencode(".jpg", face, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tofile(os.path.join(out_dir, f"{ok:06d}.jpg"))
                if ok % 500 == 0:
                    print(f"  {tag}: {ok}/{n}", flush=True)
                if ok >= n:
                    break
    print(f"{tag}: {ok} kırpık ({tried} denemede, yüz bulma oranı %{100 * ok / max(tried, 1):.0f})", flush=True)
    if ok < n:
        print(f"  UYARI: {tag} için yalnızca {ok}/{n} üretilebildi")


# ---------------------------------------------------------------- CelebA-Spoof: <split>/<kişi>/<live|spoof>/dosya
def find_split_dirs(root, max_depth=8):
    """train ve test klasörlerini bulur (içlerine girmeden; 600 bin dosyanın hepsi taranmaz). Sembolik bağlantıları izler."""
    found = {}
    for dp, dn, _ in os.walk(root, followlinks=True):
        for d in dn:
            if d.lower() in ("train", "test") and d.lower() not in found:
                found[d.lower()] = os.path.join(dp, d)
        dn[:] = [d for d in dn if d.lower() not in ("train", "test")]
        if dp[len(root):].count(os.sep) >= max_depth:
            dn[:] = []
    return found


def print_tree(root, max_depth=6, max_lines=40):
    """Klasör bulunamadığında yapıyı göstermek için (yalnızca klasör adları)."""
    n = 0
    for dp, dn, fn in os.walk(root, followlinks=True):
        depth = dp[len(root):].count(os.sep)
        print("  " * depth + (os.path.basename(dp) or dp) + f"/  ({len(dn)} klasör, {len(fn)} dosya)")
        n += 1
        dn.sort()
        dn[:] = dn[:5]  # her seviyede ilk 5 alt klasör
        if depth >= max_depth or n >= max_lines:
            dn[:] = []
        if n >= max_lines:
            break


def list_kind(person_dir, kind, k, rng):
    for e in os.listdir(person_dir):
        if e.lower() == kind and os.path.isdir(os.path.join(person_dir, e)):
            d = os.path.join(person_dir, e)
            fs = [os.path.join(d, f) for f in os.listdir(d) if f.lower().endswith(EXT)]
            return rng.sample(fs, min(k, len(fs)))
    return []


def collect(split_dir, persons, kind, per_person, rng, limit):
    out = []
    for p in persons:
        out += list_kind(os.path.join(split_dir, p), kind, per_person, rng)
        if len(out) >= limit:
            break
    rng.shuffle(out)
    return out


def run_celeba(a, rng):
    dirs = find_split_dirs(a.root)
    if "train" not in dirs or "test" not in dirs:
        print(f"train/test klasörleri bulunamadı (bulunanlar: {dirs}). {a.root} altındaki yapı:")
        print_tree(a.root)
        raise SystemExit("Yukarıdaki yapıyı bana gönderin; --root yolunu ona göre ayarlarız.")
    print("train klasörü:", dirs["train"], "| test klasörü:", dirs["test"])
    train_p = sorted(p for p in os.listdir(dirs["train"]) if os.path.isdir(os.path.join(dirs["train"], p)))
    test_p = sorted(p for p in os.listdir(dirs["test"]) if os.path.isdir(os.path.join(dirs["test"], p)))
    print(f"{len(train_p)} eğitim kişisi, {len(test_p)} test kişisi bulundu")
    rng.shuffle(train_p)
    rng.shuffle(test_p)
    nval = max(len(train_p) // 10, 1)  # doğrulama: eğitim KİŞİLERİNİN %10'u (kişi sızıntısı olmaz)
    parts = {"train": (dirs["train"], train_p[nval:], a.n_train), "valid": (dirs["train"], train_p[:nval], a.n_val),
             "test": (dirs["test"], test_p, a.n_test)}
    for split, (sdir, persons, n) in parts.items():
        for kind, cls in (("live", "real_celeba"), ("spoof", "physical")):
            cands = collect(sdir, persons, kind, a.per_person, rng, int(n * 1.8))
            emit(cands, n, os.path.join(a.out, split, cls), f"{split}/{cls}", a.workers)


# ---------------------------------------------------------------- 140k: <split>/<real|fake>/dosya
def run_ffhq(a, rng):
    ns = {"train": a.n_train, "valid": a.n_val, "test": a.n_test}
    for split, n in ns.items():
        for src, cls in (("real", "real_ffhq"), ("fake", "digital")):
            d = os.path.join(a.root, split, src)
            files = sorted(os.path.join(d, f) for f in os.listdir(d) if f.lower().endswith(EXT))
            rng.shuffle(files)
            emit(files[:int(n * 1.5)], n, os.path.join(a.out, split, cls), f"{split}/{cls}", a.workers)


# ---------------------------------------------------------------- Kendi çekimleriniz: <root>/real/*.jpg ve <root>/physical/*.jpg
def run_own(a, rng):
    """Dosya adı sırasına göre ardışık bloklar: %70 eğitim, %15 doğrulama, %15 test (aynı oturumun kareleri aynı bölüme düşer)."""
    for kind, cls in (("real", "real_own"), ("physical", "physical_own")):
        d = os.path.join(a.root, kind)
        files = sorted(os.path.join(d, f) for f in os.listdir(d) if f.lower().endswith(EXT))
        n = len(files)
        print(f"{kind}: {n} dosya")
        for split, fs in (("train", files[:int(n * .7)]), ("valid", files[int(n * .7):int(n * .85)]), ("test", files[int(n * .85):])):
            if fs:
                emit(fs, len(fs), os.path.join(a.out, split, cls), f"{split}/{cls}", a.workers)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", choices=["celeba", "ffhq", "own"], required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", default="crops")
    ap.add_argument("--n-train", type=int, default=3000, help="sınıf başına")
    ap.add_argument("--n-val", type=int, default=500)
    ap.add_argument("--n-test", type=int, default=500)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1, help="paralel işlem sayısı")
    ap.add_argument("--per-person", type=int, default=8, help="CelebA-Spoof: kişi/sınıf başına en çok görüntü")
    ap.add_argument("--zip", action="store_true", help="çıktıyı zip'le (Kaggle'dan indirmek için)")
    a = ap.parse_args()
    rng = random.Random(0)
    {"celeba": run_celeba, "ffhq": run_ffhq, "own": run_own}[a.src](a, rng)
    if a.zip:
        shutil.make_archive(a.out.rstrip("/\\"), "zip", a.out)
        print("zip hazır:", a.out.rstrip("/\\") + ".zip")


if __name__ == "__main__":
    main()