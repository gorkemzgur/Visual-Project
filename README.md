# Yüz Sunum Saldırısı Tespiti - Prototip

Gerçek yüz / dijital saldırı ayrımı yapan S3 modeli (MobileNetV3-Large + FFT frekans dalı, ~4,27 M parametre).
Arayüz Gradio ile yerel çalışır (`share=False`); görüntü, canlı web kamerası ve video sekmeleri vardır.

## Dosyalar
- `model.py`: Model tanımı (yalnızca PyTorch).
- `train.py`: Eğitim, EER eşiği ve test metrikleri (`--out` ile verilen .pth, `egitim_sonuc.json`).
- `eval_external.py`: Harici görüntü kümesinde sabit eşikle ölçüm.
- `make_subset.py`: CelebA-Spoof/140k'dan kırpık altküme üretir (3 sınıflı deney).
- `export_onnx.py`: `.pth` -> `s3.onnx`; eşik ve kırpma payı modelin içine yazılır.
- `prototip.py`: Gradio arayüzü. torch gerektirmez, yalnızca `.onnx` ile çalışır.
- `olcum.py`: Parametre ve gecikme ölçümü.
- `requirements.txt`: Gereksinimler.

## Kurulum
    pip install -r requirements.txt
Dışa aktarma ve eğitim için ayrıca `torch torchvision onnx` gerekir.

## Kullanım
Veri: 140k Real and Fake Faces (`real_vs_fake\real-vs-fake\train|valid|test\real|fake`). Yolu `--data` ile verin.

    python train.py --data <veri_yolu> --subset 2000 --epochs 1 --out deneme.pth   # hızlı deneme (ana modelin üzerine yazmaz)
    python train.py --data <veri_yolu> --weak-aug --out s3.pth           # tam eğitim (ana model)
    python export_onnx.py --weights s3.pth --margin 0.2 --threshold 0.5503
    python prototip.py

Eşik her modelin kendi doğrulama çıktısından alınır (`train.py` yazdırır).
Ana model sonuçları (140k test): APCER %0,26, BPCER %0,20, ACER %0,23, AUC %99,998.
Harici ölçüm: `python eval_external.py --real <klasör> --fake <klasör>`

`export_onnx.py` argümansız çalışırsa rastgele ağırlıklı DEMO modeli üretir; arayüz
"Karar verilemez: model eğitilmemiş" uyarısı gösterir. Dışa aktarmadan sonra arayüzü yeniden başlatın.

## Notlar
- Haar cascade için `opencv-python<5` gerekir (5.x sürümü cascade dosyalarını içermez).
- Eğitim yalnızca gerçek / StyleGAN verisiyle yapıldı; fiziksel saldırı ve yüz değiştirme için sonuç yoktur.
- Dahili test sonuçları harici verideki başarıyı göstermez (alan kayması).
