"""Hafif ve birleşik yüz saldırısı tespiti - yerel prototip (Proje önerisi Bölüm 2.8).

Akış: görüntü / video / web kamerası -> yüz algılama ve kare kırpma -> ön işleme + FFT spektrumu
      -> ONNX Runtime (CPU, FP32, batch=1) -> ikili karar + üç sınıflı tahmin + güven skoru.

Bu dosya torch GEREKTİRMEZ; tek kartlı bilgisayarda yalnızca .onnx dosyasıyla çalışır.
Arayüz yalnızca yerel çalışır (share yok), görüntüler diske kaydedilmez.

    python prototip.py                 # arayüz: http://127.0.0.1:7860
    python prototip.py --test yuz.jpg  # arayüzsüz hızlı deneme (başsız cihazlar için)
"""
import argparse
import atexit
import os
import shutil
import sys
import tempfile
import threading
import time
from dataclasses import dataclass, field

# Gradio'nun yüklenen dosyaları geçici klasöre koyması gerekir; çıkışta silinir (görüntü saklanmaz).
_TMP = tempfile.mkdtemp(prefix="yuzsaldiri_")
os.environ.setdefault("GRADIO_TEMP_DIR", _TMP)
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
atexit.register(shutil.rmtree, _TMP, ignore_errors=True)

import cv2
import numpy as np
import onnxruntime as ort

# ------------------------------------------------------------------ Sabitler (olcum.py ile aynı)
SIZE = 224
DET_MAX_SIDE = 640          # yüz algılama bu boyuta küçültülmüş görüntüde yapılır (ölçümdeki 640x480 ile uyumlu)
DEFAULT_MARGIN = 0.2        # GEÇİCİ: eğitimdeki kırpma payıyla aynı olmalı (export_onnx.py --margin)
DEFAULT_THRESHOLD = 0.5     # GEÇİCİ: doğrulama kümesindeki EER eşiği ile değiştirilecek
MEAN = np.array([0.485, 0.456, 0.406], np.float32)   # ImageNet (öğrenci omurgası)
STD = np.array([0.229, 0.224, 0.225], np.float32)
HANN = np.outer(np.hanning(SIZE), np.hanning(SIZE)).astype(np.float32)
CLASSES = ["Gerçek yüz", "Fiziksel saldırı (baskı / ekran)", "Dijital saldırı (yüz değiştirme / adversarial)"]

CASCADE = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
assert not CASCADE.empty(), "Haar cascade dosyası yüklenemedi"


# ------------------------------------------------------------------ Görüntü işleme adımları
def to_rgb(img):
    """Gradio'dan gelebilecek gri / RGBA görüntüleri 3 kanallı uint8 RGB'ye çevirir."""
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    elif img.shape[2] == 4:
        img = img[:, :, :3]
    return np.ascontiguousarray(img, dtype=np.uint8)


def detect_face(bgr):
    """En büyük yüzün (x, y, w, h) kutusunu özgün görüntü koordinatlarında döndürür; yoksa None."""
    h, w = bgr.shape[:2]
    s = min(1.0, DET_MAX_SIDE / max(h, w))
    small = cv2.resize(bgr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else bgr
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    faces = CASCADE.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(80, 80))
    if len(faces) == 0:
        return None
    x, y, fw, fh = max(faces, key=lambda f: f[2] * f[3])
    return x / s, y / s, fw / s, fh / s


def square_crop(bgr, box, margin):
    """Yüz çevresinde KARE kırpma (görüntü dışına taşarsa siyah dolgu) ve 224x224'e yeniden boyutlandırma."""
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
    face = cv2.resize(bgr[y0:y1, x0:x1], (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    return face


def preprocess(face_bgr):
    rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    rgb = (rgb - MEAN) / STD
    return np.transpose(rgb, (2, 0, 1))[None].astype(np.float32)


def make_spectrum(face_bgr):
    """Gri -> Hann penceresi -> 2B FFT -> merkezle -> log(1+|F|) -> kendi ort./std. ile standartlaştır."""
    g = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    s = np.fft.fftshift(np.fft.fft2(g * HANN))
    s = np.log1p(np.abs(s)).astype(np.float32)
    s = (s - s.mean()) / (s.std() + 1e-6)
    return s[None, None].astype(np.float32)


def spectrum_to_image(spec):
    s = spec[0, 0]
    s = np.clip((s - s.min()) / (s.max() - s.min() + 1e-6), 0, 1)
    return cv2.cvtColor(cv2.applyColorMap((s * 255).astype(np.uint8), cv2.COLORMAP_MAGMA), cv2.COLOR_BGR2RGB)


def softmax(z):
    e = np.exp(z - z.max())
    return e / e.sum()


# ------------------------------------------------------------------ Sonuç ve dedektör
@dataclass
class Result:
    face_found: bool = False
    box: tuple = None                 # (x, y, w, h) özgün görüntüde
    face_rgb: np.ndarray = None       # 224x224 kırpık (yalnızca extras=True)
    spec_img: np.ndarray = None       # spektrum görseli (yalnızca extras=True)
    probs: np.ndarray = None          # [p_gerçek, p_fiziksel, p_dijital]
    attack_score: float = None        # p_fiziksel + p_dijital (Bölüm 2.5.4)
    is_attack: bool = None
    ms: dict = field(default_factory=dict)


class AttackDetector:
    def __init__(self, onnx_path, threads=4, margin=None, threshold=None):
        cv2.setNumThreads(threads)    # ONNX Runtime ve OpenCV iş parçacığı sayıları birlikte sınırlanır (Bölüm 2.7)
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(onnx_path, sess_options=so, providers=["CPUExecutionProvider"])
        names = [i.name for i in self.sess.get_inputs()]
        self.use_freq = "spectrum" in names
        meta = self.sess.get_modelmeta().custom_metadata_map
        self.weights = meta.get("weights", "unknown")
        self.demo = self.weights != "trained"
        self.margin = margin if margin is not None else float(meta.get("margin", DEFAULT_MARGIN))
        self.threshold = threshold if threshold is not None else float(meta.get("threshold", DEFAULT_THRESHOLD))
        self.threads = threads
        self.lock = threading.Lock()  # Haar sınıflandırıcısı iş parçacığı güvenli değil; Gradio olayları eşzamanlı olabilir

    def analyze(self, rgb, extras=False):
        rgb = to_rgb(rgb)
        r = Result()
        with self.lock:
            t0 = time.perf_counter()
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            box = detect_face(bgr)
            if box is None:
                r.ms = {"Yüz algılama": (time.perf_counter() - t0) * 1000}
                r.ms["Toplam"] = r.ms["Yüz algılama"]
                return r
            face = square_crop(bgr, box, self.margin)
            t1 = time.perf_counter()
            x = preprocess(face)
            t2 = time.perf_counter()
            feeds = {"image": x}
            spec = None
            if self.use_freq:
                spec = make_spectrum(face)
                feeds["spectrum"] = spec
            t3 = time.perf_counter()
            logits = self.sess.run(None, feeds)[0][0]
            t4 = time.perf_counter()
        r.face_found, r.box = True, box
        r.probs = softmax(logits.astype(np.float64))
        r.attack_score = float(r.probs[1] + r.probs[2])
        r.is_attack = r.attack_score >= self.threshold
        r.ms = {"Yüz algılama + kırpma": (t1 - t0) * 1000, "Ön işleme": (t2 - t1) * 1000,
                "FFT / spektrum": (t3 - t2) * 1000, "Model (ONNX)": (t4 - t3) * 1000,
                "Toplam": (t4 - t0) * 1000}
        if extras:
            r.face_rgb = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
            if spec is not None:
                r.spec_img = spectrum_to_image(spec)
        return r


# ------------------------------------------------------------------ Çıktı biçimlendirme
def annotate(rgb, r, demo):
    """Yüz kutusunu çizer. Demo modunda renk tarafsızdır (karar izlenimi vermesin). Yazılar ASCII (OpenCV Türkçe harf çizemez)."""
    out = to_rgb(rgb).copy()
    if not r.face_found:
        return out
    x, y, w, h = [int(v) for v in r.box]
    if demo:
        color, text = (120, 120, 120), f"DEMO skor {r.attack_score:.2f}"
    elif r.is_attack:
        color, text = (220, 40, 40), f"SALDIRI {r.attack_score:.2f}"
    else:
        color, text = (40, 170, 70), f"GERCEK {r.attack_score:.2f}"
    th = max(2, out.shape[1] // 320)
    scale = max(0.5, out.shape[1] / 900)
    cv2.rectangle(out, (x, y), (x + w, y + h), color, th)
    cv2.putText(out, text, (x, max(y - 8, int(24 * scale))), cv2.FONT_HERSHEY_SIMPLEX, scale, color, th, cv2.LINE_AA)
    return out


def probs_dict(r):
    return {c: float(p) for c, p in zip(CLASSES, r.probs)}


def decision_md(r, det):
    if not r.face_found:
        return "### Yüz bulunamadı\nYüzün öne dönük, yeterince büyük (en az ~80 piksel) ve aydınlık olduğundan emin olun."
    top = CLASSES[int(np.argmax(r.probs))]
    detail = (f"- İkili saldırı skoru (p_fiziksel + p_dijital): **{r.attack_score:.3f}** (eşik {det.threshold:.2f})\n"
              f"- Üç sınıflı tahmin (ikincil çıktı): **{top}**")
    if det.demo:
        return ("### Karar verilemez: model eğitilmemiş\nAğırlıklar rastgele olduğundan aşağıdaki sayılar bir "
                "başarı sonucu değildir; yalnızca arayüz ve işlem hattının çalıştığını gösterir.\n" + detail)
    verdict = "SALDIRI ŞÜPHESİ" if r.is_attack else "GERÇEK YÜZ"
    return f"### Karar: {verdict}\n{detail}"


def timing_md(r, det):
    rows = "\n".join(f"| {k} | {v:.2f} |" for k, v in r.ms.items())
    fps = f"{1000 / r.ms['Toplam']:.1f}" if r.ms.get("Toplam") else "-"
    return (f"| Adım | ms |\n|---|---|\n{rows}\n\nUçtan uca yaklaşık **{fps} FPS** "
            f"(ONNX Runtime CPU, FP32, batch=1, {det.threads} iş parçacığı). "
            f"Tek bir çağrının süresi gürültülüdür; ciddi ölçüm için olcum.py kullanın.")


def banner_md(det, onnx_path):
    if det.demo:
        return (f"> **DEMO MODU.** `{os.path.basename(onnx_path)}` rastgele ağırlıklıdır (eğitim henüz yapılmadı); "
                f"sonuçlar anlamsızdır. Eğitilmiş model için `export_onnx.py --weights ...` kullanın.")
    return f"> Model: `{os.path.basename(onnx_path)}` (eğitilmiş ağırlık) | eşik {det.threshold:.2f} | kırpma payı {det.margin:.2f}"


# ------------------------------------------------------------------ Gradio arayüzü
def webcam_image(gr):
    """Aynalamasız canlı kamera girişi; Gradio 4/5 (mirror_webcam) ve 6 (webcam_options) için uyumlu."""
    kw = dict(sources=["webcam"], streaming=True, type="numpy", image_mode="RGB", label="Kamera")
    try:
        return gr.Image(**kw, webcam_options=gr.WebcamOptions(mirror=False))
    except (TypeError, AttributeError):
        return gr.Image(**kw, mirror_webcam=False)


def build_ui(det, onnx_path):
    import gradio as gr

    def run_image(img):
        if img is None:
            return None, None, None, None, "Lütfen bir görüntü yükleyin.", ""
        r = det.analyze(img, extras=True)
        if not r.face_found:
            return to_rgb(img), None, None, None, decision_md(r, det), timing_md(r, det)
        return (annotate(img, r, det.demo), r.face_rgb, r.spec_img, probs_dict(r),
                decision_md(r, det), timing_md(r, det))

    def run_stream(img):
        if img is None:
            return None, None, ""
        r = det.analyze(img)
        if not r.face_found:
            return to_rgb(img), None, decision_md(r, det)
        return annotate(img, r, det.demo), probs_dict(r), decision_md(r, det) + f"\n\n{r.ms['Toplam']:.1f} ms"

    def run_video(path, n_frames):
        if not path:
            return None, "Lütfen bir video yükleyin.", [], []
        cap = cv2.VideoCapture(path)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total > 0:
            wanted = sorted(set(np.linspace(0, total - 1, int(n_frames)).astype(int).tolist()))
            frames = []
            for i in wanted:
                cap.set(cv2.CAP_PROP_POS_FRAMES, i)
                ok, f = cap.read()
                if ok:
                    frames.append((i, f))
        else:  # kare sayısı okunamıyorsa hepsini oku ve seyrelt
            allf = []
            while True:
                ok, f = cap.read()
                if not ok:
                    break
                allf.append(f)
            idx = np.linspace(0, len(allf) - 1, min(int(n_frames), len(allf))).astype(int) if allf else []
            frames = [(int(i), allf[i]) for i in idx]
        cap.release()
        if not frames:
            return None, "Video okunamadı.", [], []

        table, gallery, probs, scores, ms = [], [], [], [], []
        for i, f in frames:
            rgb = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
            r = det.analyze(rgb)
            if r.face_found:
                probs.append(r.probs)
                scores.append(r.attack_score)
                ms.append(r.ms["Toplam"])
                table.append([i, "evet", *[round(float(p), 3) for p in r.probs], round(r.attack_score, 3)])
            else:
                table.append([i, "hayır", None, None, None, None])
            gallery.append((annotate(rgb, r, det.demo), f"kare {i}"))
        if not probs:
            return None, f"{len(frames)} karede yüz bulunamadı.", table, gallery
        mean_p = np.mean(probs, axis=0)
        mean_s = float(np.mean(scores))
        found = f"{len(probs)}/{len(frames)} karede yüz bulundu; ortalama {np.mean(ms):.1f} ms/kare."
        if det.demo:
            head = "### Karar verilemez: model eğitilmemiş"
        else:
            head = "### Karar: " + ("SALDIRI ŞÜPHESİ" if mean_s >= det.threshold else "GERÇEK YÜZ")
        summary = (f"{head}\n- Kare ortalaması saldırı skoru: **{mean_s:.3f}** (eşik {det.threshold:.2f})\n- {found}")
        return {c: float(p) for c, p in zip(CLASSES, mean_p)}, summary, table, gallery

    with gr.Blocks(title="Yüz Saldırısı Tespiti - Prototip", analytics_enabled=False) as demo:
        gr.Markdown("# Hafif ve Birleşik Yüz Saldırısı Tespiti (yerel prototip)\n"
                    "Gerçek yüz / fiziksel saldırı (baskı, ekran) / dijital saldırı (yüz değiştirme, adversarial). "
                    "Görüntüler yalnızca bu bilgisayarda işlenir ve kaydedilmez.")
        gr.Markdown(banner_md(det, onnx_path))
        with gr.Tabs():
            with gr.Tab("Görüntü"):
                with gr.Row():
                    inp = gr.Image(type="numpy", image_mode="RGB", sources=["upload", "clipboard"],
                                   label="Yüz görüntüsü")
                    out_img = gr.Image(label="Algılanan yüz", interactive=False)
                btn = gr.Button("Analiz et", variant="primary")
                with gr.Row():
                    out_face = gr.Image(label="Modele giren kırpık (224x224)", interactive=False)
                    out_spec = gr.Image(label="Frekans dalı girdisi (log-genlik spektrumu)", interactive=False)
                    out_lbl = gr.Label(label="Sınıf olasılıkları")
                out_md = gr.Markdown()
                out_t = gr.Markdown()
                outs = [out_img, out_face, out_spec, out_lbl, out_md, out_t]
                btn.click(run_image, inp, outs)
                inp.upload(run_image, inp, outs)

            with gr.Tab("Web kamerası (canlı)"):
                cam = webcam_image(gr)
                with gr.Row():
                    cam_out = gr.Image(label="Sonuç", interactive=False)
                    cam_lbl = gr.Label(label="Sınıf olasılıkları")
                cam_md = gr.Markdown()
                cam.stream(run_stream, cam, [cam_out, cam_lbl, cam_md], stream_every=0.5, time_limit=120)

            with gr.Tab("Video"):
                vid = gr.Video(sources=["upload", "webcam"], label="Video")
                nfr = gr.Slider(4, 48, value=16, step=1, label="Örneklenecek kare sayısı")
                vbtn = gr.Button("Videoyu analiz et", variant="primary")
                v_lbl = gr.Label(label="Kare ortalaması sınıf olasılıkları")
                v_md = gr.Markdown()
                v_tab = gr.Dataframe(headers=["kare", "yüz", "p_gerçek", "p_fiziksel", "p_dijital", "saldırı skoru"],
                                     label="Kare bazında sonuçlar", interactive=False)
                v_gal = gr.Gallery(label="Analiz edilen kareler", columns=4, height="auto")
                vbtn.click(run_video, [vid, nfr], [v_lbl, v_md, v_tab, v_gal])
    return demo


# ------------------------------------------------------------------ Giriş noktası
def ensure_model(path):
    if os.path.exists(path):
        return
    print(f"{path} bulunamadı; rastgele ağırlıklı DEMO modeli üretiliyor (torch gerekir)...")
    try:
        from export_onnx import export
        export(path)
    except ImportError:
        sys.exit(f"HATA: {path} yok ve export_onnx.py / torch bulunamadı. Dizüstü bilgisayarda "
                 f"'python export_onnx.py' çalıştırıp {path} dosyasını buraya kopyalayın.")


def quick_test(det, img_path, runs=20):
    bgr = cv2.imdecode(np.fromfile(img_path, np.uint8), cv2.IMREAD_COLOR)  # Türkçe karakterli yollar için
    if bgr is None:
        sys.exit(f"Görüntü okunamadı: {img_path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    r = det.analyze(rgb)
    if not r.face_found:
        sys.exit("Yüz bulunamadı.")
    p = [round(float(v), 3) for v in r.probs]
    print(f"olasılıklar gerçek/fiziksel/dijital = {p}, saldırı skoru {r.attack_score:.3f}, demo={det.demo}")
    tot = [det.analyze(rgb).ms["Toplam"] for _ in range(runs)]
    print(f"uçtan uca: medyan {np.median(tot):.2f} ms, ort. {np.mean(tot):.2f} ms ({det.threads} iş parçacığı)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", default="s3.onnx")
    ap.add_argument("--threads", type=int, default=4, help="H4 koşulu: 4 iş parçacığı")
    ap.add_argument("--threshold", type=float, help="verilmezse modelin içindeki değer kullanılır")
    ap.add_argument("--margin", type=float, help="verilmezse modelin içindeki değer kullanılır")
    ap.add_argument("--host", default="127.0.0.1", help="yalnızca yerel erişim")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--test", metavar="GORSEL", help="arayüz açmadan tek görüntüyle hızlı deneme")
    a = ap.parse_args()

    ensure_model(a.onnx)
    det = AttackDetector(a.onnx, a.threads, a.margin, a.threshold)
    print(f"Model: {a.onnx} | ağırlık: {det.weights} | frekans dalı: {det.use_freq} | "
          f"eşik {det.threshold} | kırpma payı {det.margin} | {det.threads} iş parçacığı")
    if a.test:
        return quick_test(det, a.test)
    build_ui(det, a.onnx).launch(server_name=a.host, server_port=a.port, share=False, show_error=True)


if __name__ == "__main__":
    main()
