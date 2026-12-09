import os, time, statistics
import cv2, numpy as np, onnxruntime as ort
import torch, torch.nn as nn, torchvision.models as models
from ptflops import get_model_complexity_info

print("Mantıksal işlemci sayısı:", os.cpu_count())

# ---------- Modeller ----------
class FreqBranch(nn.Module):
    def __init__(self):
        super().__init__()
        def blk(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, stride=2, padding=1, bias=False),
                                 nn.BatchNorm2d(o), nn.ReLU(inplace=True))
        self.net = nn.Sequential(blk(1, 16), blk(16, 32), blk(32, 64), blk(64, 64),
                                 nn.AdaptiveAvgPool2d(1), nn.Flatten())
    def forward(self, x):
        return self.net(x)

class FaceAttackNet(nn.Module):
    def __init__(self, use_freq=False):
        super().__init__()
        self.use_freq = use_freq
        self.backbone = models.mobilenet_v3_large(weights=None)
        self.backbone.classifier = self.backbone.classifier[:-1]   # 1280 boyutlu gömme
        self.freq = FreqBranch() if use_freq else None
        self.head = nn.Linear(1280 + (64 if use_freq else 0), 3)
    def forward(self, img, spec=None):
        f = self.backbone(img)
        if self.use_freq:
            f = torch.cat([f, self.freq(spec)], dim=1)
        return self.head(f)

# ---------- Yardımcılar ----------
def make_sess(path, threads=None):
    so = ort.SessionOptions()
    if threads is not None:
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
    return ort.InferenceSession(path, sess_options=so, providers=['CPUExecutionProvider'])

def stats(fn, warmup=30, runs=300):
    for _ in range(warmup):
        fn()
    t = []
    for _ in range(runs):
        s = time.perf_counter(); fn(); t.append((time.perf_counter() - s) * 1000)
    t.sort()
    return statistics.mean(t), statistics.stdev(t), statistics.median(t), t[int(0.95 * len(t))]

def report(label, r):
    print(f"  {label}: ort {r[0]:.2f} ms, std {r[1]:.2f}, medyan {r[2]:.2f}, p95 {r[3]:.2f}")

# ---------- Yüz kırpma, ön işleme, spektrum ----------
cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
MEAN = np.array([0.485, 0.456, 0.406], np.float32)   # geçici: ImageNet
STD  = np.array([0.229, 0.224, 0.225], np.float32)
HANN = np.outer(np.hanning(224), np.hanning(224)).astype(np.float32)

def crop_face(bgr, margin=0.2, size=224):   # margin geçici; veri setinin kırpma payına göre ayarlanacak
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(80, 80))
    if len(faces) == 0:
        return None
    x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
    cx, cy = x + w / 2, y + h / 2
    side = max(w, h) * (1 + 2 * margin)
    x0, y0 = int(max(cx - side / 2, 0)), int(max(cy - side / 2, 0))
    x1, y1 = int(min(cx + side / 2, bgr.shape[1])), int(min(cy + side / 2, bgr.shape[0]))
    return cv2.resize(bgr[y0:y1, x0:x1], (size, size), interpolation=cv2.INTER_AREA)

def preprocess(face_bgr):
    rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    rgb = (rgb - MEAN) / STD
    return np.transpose(rgb, (2, 0, 1))[None].astype(np.float32)

def make_spectrum(face_bgr):
    g = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    s = np.fft.fftshift(np.fft.fft2(g * HANN))
    s = np.log1p(np.abs(s)).astype(np.float32)
    s = (s - s.mean()) / (s.std() + 1e-6)
    return s[None, None].astype(np.float32)

# ---------- Test görüntüsü (web kamerası boyutu: 640x480) ----------
img = cv2.imread("yuz.jpg")
assert img is not None, "yuz.jpg bulunamadı (betikle aynı klasörde olmalı)"
bgr = cv2.resize(img, (640, 480))
face = crop_face(bgr)
assert face is not None, "Yüz bulunamadı; farklı bir fotoğraf deneyin"
x, spec = preprocess(face), make_spectrum(face)

# ---------- 1) Ön adım süreleri ----------
print("\nÖn adımlar:")
report("Yüz algılama+kırpma", stats(lambda: crop_face(bgr), 20, 200))
report("Ön işleme (RGB+normalize)", stats(lambda: preprocess(face), 20, 200))
report("FFT/spektrum", stats(lambda: make_spectrum(face), 20, 200))

# ---------- 2) S0 ve S2: parametre, MAC, ONNX, iş parçacığı taraması ----------
for name, use_freq in (("s0", False), ("s2", True)):
    m = FaceAttackNet(use_freq).eval()
    params = sum(p.numel() for p in m.parameters())
    ctor = (lambda _: {"img": torch.randn(1, 3, 224, 224), "spec": torch.randn(1, 1, 224, 224)}) if use_freq \
           else (lambda _: {"img": torch.randn(1, 3, 224, 224)})
    try:
        macs, _ = get_model_complexity_info(m, (3, 224, 224), input_constructor=ctor,
                                            as_strings=True, print_per_layer_stat=False)
    except Exception as e:
        macs = f"ölçülemedi ({e})"
    print(f"\n{name.upper()}: parametre {params/1e6:.3f} M, MAC {macs}")

    args  = (torch.randn(1, 3, 224, 224), torch.randn(1, 1, 224, 224)) if use_freq else (torch.randn(1, 3, 224, 224),)
    names = ['image', 'spectrum'] if use_freq else ['image']
    torch.onnx.export(m, args, f"{name}.onnx", opset_version=18,
                      input_names=names, output_names=['logits'])

    arrays = [x, spec] if use_freq else [x]
    for th in (1, 2, 4, 8, None):
        sess = make_sess(f"{name}.onnx", th)
        feeds = {i.name: a for i, a in zip(sess.get_inputs(), arrays)}
        report(f"{th or 'varsayılan'} iş parçacığı (yalnızca model)", stats(lambda: sess.run(None, feeds)))

# ---------- 3) Uçtan uca: algılama + ön işleme (+ FFT) + model ----------
print("\nUçtan uca (algılama + ön işleme + model):")
for th in (1, None):
    s0, s2 = make_sess("s0.onnx", th), make_sess("s2.onnx", th)
    def e2e_s0():
        f = crop_face(bgr)
        return s0.run(None, {'image': preprocess(f)})
    def e2e_s2():
        f = crop_face(bgr)
        return s2.run(None, {'image': preprocess(f), 'spectrum': make_spectrum(f)})
    report(f"S0, {th or 'varsayılan'} iş parçacığı", stats(e2e_s0, 10, 200))
    report(f"S2, {th or 'varsayılan'} iş parçacığı", stats(e2e_s2, 10, 200))