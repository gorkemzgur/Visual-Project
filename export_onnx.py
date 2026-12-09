"""PyTorch modelini ONNX'e aktarır ve çıktıların aynı olduğunu doğrular.

Dizüstü bilgisayarda çalıştırılır (torch gerekir). Üretilen .onnx dosyası
tek kartlı bilgisayara kopyalanır; orada torch gerekmez.

Kullanım:
    python export_onnx.py                          # rastgele ağırlık (DEMO)
    python export_onnx.py --weights s3.pth --margin 0.2 --threshold 0.43

Eğitimden sonra eşik (doğrulama kümesinde APCER = BPCER noktası) ve kırpma payı
(margin) modelin içine yazılır; prototip bunları dosyadan okur, böylece eğitimdeki
ve çıkarımdaki ayarların birbirinden sapması önlenir.
"""


def export(out="s3.onnx", weights=None, variant="s3", margin=0.2, threshold=0.5):
    import numpy as np
    import onnx
    import onnxruntime as ort
    import torch
    from model import FaceAttackNet

    torch.manual_seed(0)
    use_freq = variant == "s3"
    model = FaceAttackNet(use_freq=use_freq).eval()

    if weights:
        state = torch.load(weights, map_location="cpu")
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        model.load_state_dict(state)
        weights_tag = "trained"
    else:
        weights_tag = "random"

    img = torch.randn(1, 3, 224, 224)
    spec = torch.randn(1, 1, 224, 224)
    args = (img, spec) if use_freq else (img,)
    names = ["image", "spectrum"] if use_freq else ["image"]
    kw = dict(input_names=names, output_names=["logits"], opset_version=18)
    try:
        torch.onnx.export(*(model, args, out), **{"dynamo": False}, **kw)
    except TypeError:  # eski torch sürümlerinde dynamo parametresi yok
        torch.onnx.export(*(model, args, out), **kw)

    m = onnx.load(out)
    for k, v in {"weights": weights_tag, "variant": variant,
                 "margin": margin, "threshold": threshold}.items():
        p = m.metadata_props.add()
        p.key, p.value = k, str(v)
    onnx.save(m, out)

    # PyTorch ile ONNX Runtime çıktılarını karşılaştır
    sess = ort.InferenceSession(out, providers=["CPUExecutionProvider"])
    feeds = {"image": img.numpy()}
    if use_freq:
        feeds["spectrum"] = spec.numpy()
    with torch.no_grad():
        ref = model(*args).numpy()
    got = sess.run(None, feeds)[0]
    diff = float(np.abs(ref - got).max())
    n_params = sum(p.numel() for p in model.parameters())
    print(f"{out}: {variant.upper()}, {n_params / 1e6:.3f} M parametre, "
          f"ağırlık={weights_tag}, torch-ORT en büyük fark={diff:.2e}")
    assert diff < 1e-3, "ONNX çıktısı PyTorch ile uyuşmuyor"
    return out


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="s3.onnx")
    ap.add_argument("--weights", default=None,
                    help="eğitilmiş state_dict (.pth); verilmezse rastgele ağırlık")
    ap.add_argument("--variant", default="s3", choices=["s3", "s0"],
                    help="s3: frekans dalı var (S2/S3 çıkarım mimarisi), s0: yalnızca omurga")
    ap.add_argument("--margin", type=float, default=0.2,
                    help="eğitimde kullanılan yüz kırpma payı")
    ap.add_argument("--threshold", type=float, default=0.5,
                    help="doğrulama kümesinde APCER=BPCER noktasından alınan eşik")
    a = ap.parse_args()
    export(a.out, a.weights, a.variant, a.margin, a.threshold)
