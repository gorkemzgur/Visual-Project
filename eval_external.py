"""Harici (eğitimde hiç kullanılmamış) bir görüntü kümesinde sabit eşikle ölçüm yapar.

Amaç: dahili test kümesindeki %99+ sonucun yeni veride de geçerli olup olmadığını göstermek
(alan kayması). İki klasör verilir: gerçek yüzler ve saldırı (sahte) yüzler. Eşik DEĞİŞTİRİLMEZ;
modelin içindeki (export_onnx.py --threshold ile yazılan) değer kullanılır.

Kullanım:
    python eval_external.py --real dis_test/real --fake dis_test/fake
    python eval_external.py --real dis_test/real --fake dis_test/fake --no-detect   # görüntüler zaten yüz kırpığıysa
    python eval_external.py --real ... --fake ... --limit 500 --out dis_test_sonuc.json

Varsayılan işlem hattı prototip.py ile aynıdır (Haar yüz algılama + kare kırpma). Yüz bulunamayan
görüntüler ölçüme girmez, ayrıca sayılır. --no-detect: train.py'deki gibi ortadan kare kırpma (--crop).
Pozitif sınıf = saldırı. APCER = kaçırılan saldırı oranı, BPCER = saldırı sanılan gerçek oranı.
torch gerekmez.
"""
import argparse
import json
import os
import random
import sys
import types

import numpy as np

EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def _import_prototip():
    """prototip.py gradio'yu içe aktarabilir; ölçüm için arayüz gerekmez, yoksa boş modülle geç."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    try:
        import prototip
    except ModuleNotFoundError as e:
        if e.name != "gradio":
            raise
        sys.modules["gradio"] = types.ModuleType("gradio")
        import prototip
    return prototip


def list_images(root, limit, seed=0):
    files = []
    for d, _, fs in os.walk(root):
        files += [os.path.join(d, f) for f in fs if f.lower().endswith(EXT)]
    files.sort()
    random.Random(seed).shuffle(files)
    return files[:limit] if limit else files


def auc_score(y, s):
    """Sıra tabanlı AUC (bağlar için ortalama sıra)."""
    y, s = np.asarray(y), np.asarray(s, np.float64)
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s))
    ss = s[order]
    i = 0
    while i < len(ss):
        j = i
        while j + 1 < len(ss) and ss[j + 1] == ss[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    n1, n0 = int(y.sum()), int((1 - y).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def rates(y, s, thr):
    y, s = np.asarray(y), np.asarray(s)
    pred = s >= thr
    att, real = y == 1, y == 0
    apcer = float((~pred[att]).mean() * 100) if att.any() else float("nan")
    bpcer = float(pred[real].mean() * 100) if real.any() else float("nan")
    return apcer, bpcer, (apcer + bpcer) / 2, float((pred == att).mean() * 100)


def eer_point(y, s):
    best = (1e9, 0.5, 0.0)
    for t in np.unique(s):
        a, b, _, _ = rates(y, s, t)
        if abs(a - b) < best[0]:
            best = (abs(a - b), float(t), (a + b) / 2)
    return best[2], best[1]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--real", required=True, help="gerçek yüz görüntülerinin klasörü (alt klasörlerle birlikte taranır)")
    ap.add_argument("--fake", required=True, help="saldırı / sahte yüz görüntülerinin klasörü")
    ap.add_argument("--onnx", default="s3.onnx")
    ap.add_argument("--threshold", type=float, help="verilmezse modelin içindeki değer (değiştirmeyin)")
    ap.add_argument("--margin", type=float, help="verilmezse modelin içindeki değer")
    ap.add_argument("--no-detect", action="store_true", help="yüz algılama yok; ortadan kare kırpma (train.py ile aynı)")
    ap.add_argument("--crop", type=float, default=0.75, help="--no-detect için kırpma oranı (train.py varsayılanı)")
    ap.add_argument("--limit", type=int, default=0, help="her sınıftan en çok bu kadar görüntü (rastgele, sabit tohum)")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", default="dis_test_sonuc.json")
    a = ap.parse_args()

    for p in (a.real, a.fake):
        if not os.path.isdir(p):
            sys.exit(f"HATA: klasör yok: {p}")
    pt = _import_prototip()
    import cv2
    det = pt.AttackDetector(a.onnx, a.threads, a.margin, a.threshold)
    if det.demo:
        print("UYARI: model eğitilmemiş (rastgele ağırlık); sonuçlar anlamsızdır.")
    print(f"Model: {a.onnx} | eşik {det.threshold} | "
          f"{'ortadan kırpma %.2f' % a.crop if a.no_detect else 'Haar + kırpma payı %.2f' % det.margin}")

    def score(path):
        bgr = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)  # Türkçe karakterli yollar için
        if bgr is None:
            return None, "okunamadı"
        if a.no_detect:
            h, w = bgr.shape[:2]
            m = min(h, w)
            side = int(m * a.crop)
            x0, y0 = (w - side) // 2, (h - side) // 2
            face = cv2.resize(bgr[y0:y0 + side, x0:x0 + side], (pt.SIZE, pt.SIZE), interpolation=cv2.INTER_AREA)
            feeds = {"image": pt.preprocess(face)}
            if det.use_freq:
                feeds["spectrum"] = pt.make_spectrum(face)
            p = pt.softmax(det.sess.run(None, feeds)[0][0].astype(np.float64))
            return float(p[1] + p[2]), None
        r = det.analyze(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        return (r.attack_score, None) if r.face_found else (None, "yüz bulunamadı")

    y, s, skipped = [], [], {"real": {}, "fake": {}}
    n_total = {}
    for name, root, lab in (("real", a.real, 0), ("fake", a.fake, 1)):
        files = list_images(root, a.limit)
        n_total[name] = len(files)
        if not files:
            sys.exit(f"HATA: {root} içinde görüntü yok")
        for i, f in enumerate(files, 1):
            sc, why = score(f)
            if sc is None:
                skipped[name][why] = skipped[name].get(why, 0) + 1
            else:
                y.append(lab)
                s.append(sc)
            if i % 200 == 0 or i == len(files):
                print(f"  {name}: {i}/{len(files)}", end="\r")
        print()

    if len(set(y)) < 2:
        sys.exit("HATA: iki sınıftan da ölçülebilen görüntü yok (yüz bulunamıyor olabilir; --no-detect deneyin)")
    y, s = np.array(y), np.array(s)
    apcer, bpcer, acer, acc = rates(y, s, det.threshold)
    eer, eer_thr = eer_point(y, s)
    res = {
        "esik_sabit": det.threshold,
        "islem_hatti": "ortadan_kirpma_%.2f" % a.crop if a.no_detect else "haar_margin_%.2f" % det.margin,
        "gercek_olculen": int((y == 0).sum()), "saldiri_olculen": int((y == 1).sum()),
        "atlanan": skipped,
        "APCER_%": round(apcer, 3), "BPCER_%": round(bpcer, 3), "ACER_%": round(acer, 3),
        "dogruluk_%": round(acc, 3), "AUC_%": round(auc_score(y, s) * 100, 3),
        "bilgi_EER_%": round(eer, 3), "bilgi_EER_esigi": round(eer_thr, 4),
    }
    print(json.dumps(res, ensure_ascii=False, indent=2))
    for name in ("real", "fake"):
        k = sum(skipped[name].values())
        if k:
            print(f"Not: {name} içinde {k}/{n_total[name]} görüntü atlandı {skipped[name]}")
    print("Not: bilgi_EER_esigi yalnızca bilgi içindir; eşiği bu kümeye göre ayarlamayın (harici ölçüm geçerliliğini yitirir).")
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print(f"Kaydedildi: {a.out}")


if __name__ == "__main__":
    main()
