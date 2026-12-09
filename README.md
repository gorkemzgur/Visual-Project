# Dijital ve Fiziksel Yüz Saldırısı Tespiti - Prototip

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

## Çalıştırma Adımları

### A) Hazır modelle arayüzü açmak (eğitim gerekmez)
Depoda eğitilmiş `s3.pth` ve `s3.onnx` bulunur; arayüz için yalnızca `s3.onnx` yeterlidir.

1. Depoyu indirin ve klasöre girin:

       git clone https://github.com/gorkemzgur/Visual-Project.git
       cd Visual-Project

2. Gereksinimleri kurun (Python 3.10+ önerilir):

       pip install -r requirements.txt

3. Arayüzü başlatın:

       python prototip.py

4. Tarayıcıda `http://127.0.0.1:7860` adresini açın. Üstteki notta "eğitilmiş ağırlık", eşik ve kırpma payı görünmelidir.
   "DEMO MODU" görünürse `s3.onnx` eğitilmemiş (rastgele) ağırlıklıdır; B adımlarıyla yeniden üretin.
5. Durdurmak için terminalde `Ctrl + C`.

Tek görüntüyle arayüzsüz deneme: `python prototip.py --test yuz.jpg`

### B) Modeli sıfırdan eğitmek
1. Veri setini indirin: Kaggle'da "140k Real and Fake Faces" (`xhlulu/140k-real-and-fake-faces`).
   Zip'i açın; şu yapı oluşmalıdır (veri depoya dahil değildir):

       real_vs_fake/real-vs-fake/{train,valid,test}/{real,fake}/

2. Eğitim ve dışa aktarma için CUDA'lı PyTorch ve ek paketleri kurun
   (CUDA sürümünüze göre `cu126` değişebilir; GPU yoksa CPU sürümü de çalışır ama yavaştır):

       pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
       pip install onnx "opencv-python<5"
       python -c "import torch; print(torch.cuda.is_available())"

3. Hızlı deneme (birkaç dakika; "Cihaz: cuda" yazmalı):

       python train.py --data "<veri_yolu>\real_vs_fake\real-vs-fake" --subset 2000 --epochs 1 --out deneme.pth

4. Tam eğitim (RTX 4060 ile yaklaşık 15 dakika). Bittiğinde test sonuçlarını ve doğrulama kümesinden hesaplanan eşiği yazdırır:

       python train.py --data "<veri_yolu>\real_vs_fake\real-vs-fake" --weak-aug --out s3.pth

5. ONNX'e aktarın; yazdırılan eşiği `--threshold` olarak verin:

       python export_onnx.py --weights s3.pth --margin 0.2 --threshold <eşik>

   Çıktıda `ağırlık=trained` ve `torch-ORT en büyük fark` (< 1e-3) görünmelidir.
6. Arayüzü (yeniden) başlatın: `python prototip.py`

Windows'ta veri yükleme hatası alırsanız `train.py` komutuna `--workers 0` ekleyin.

### C) Harici veride ölçüm (isteğe bağlı)
Eğitimde kullanılmamış görüntü klasörleriyle, eşiği değiştirmeden:

    python eval_external.py --real <gerçek_klasörü> --fake <sahte_klasörü>

Görüntüler zaten yüz kırpığıysa `--no-detect` ekleyin. Sonuçlar `dis_test_sonuc.json` dosyasına yazılır.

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
