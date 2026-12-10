# Yüz Saldırısı Tespiti - Prototip (Görüntü İşleme)

Sınıflar: **0 = gerçek yüz, 1 = fiziksel saldırı (baskı/ekran), 2 = dijital saldırı (StyleGAN vb.)**.
Model: MobileNetV3-Large + FFT frekans dalı (S3, ~4,27 M parametre). Çıkarım: ONNX Runtime, CPU. Arayüz: yerel Gradio.
Karar skoru = p(fiziksel) + p(dijital); eşik üstü "saldırı şüphesi".

## Hangi dosya ne işe yarar
| Dosya | Görevi | Gerekli mi? |
|---|---|---|
| `prototip.py` | Arayüz + yüz algılama + ONNX çıkarımı (`torch` gerekmez) | Çalıştırmak için evet |
| `s3.onnx` | Eğitilmiş model (eşik ve kırpma payı içinde yazılı) | Çalıştırmak için evet |
| `requirements.txt` | Paket listesi | Evet |
| `model.py` | Model tanımı | Eğitim / dışa aktarma için |
| `train.py` | Eğitim (ağırlık: `s3.pth`, sonuç: `egitim_sonuc.json`) | Eğitim için |
| `export_onnx.py` | `s3.pth` -> `s3.onnx`, PyTorch ile karşılaştırır | Eğitim için |
| `make_subset.py` | Veri setlerinden 224x224 yüz kırpığı üretir | Eğitim için |
| `kaggle_celeba_altkume.ipynb` | CelebA-Spoof'tan Kaggle üzerinde altküme çıkarır | Eğitim için |
| `topla.py` | Webcam'den kendi örneklerinizi toplar | İsteğe bağlı |
| `olcum.py` | Parametre / MAC / gecikme ölçümü (`yuz.jpg` ve `ptflops` ister) | Rapor ölçümleri için |

Otomatik oluşanlar, gönderilmesin: `__pycache__/`, `.gradio/`. `lightweight_attack_model.onnx(.data)` eski ilk prototipten kalmadır, kullanılmıyor.

## Sadece çalıştırmak (eğitmeden)
```
pip install -r requirements.txt
python prototip.py            # http://127.0.0.1:7860
python prototip.py --test yuz.jpg    # arayüzsüz hızlı deneme
```
`s3.onnx` yoksa rastgele ağırlıklı DEMO modeli üretilir ve arayüz "model eğitilmemiş" uyarısı verir (karar vermez).

## Baştan eğitmek (sırayla)
1. **Kurulum.** GPU varsa CUDA'lı torch: `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126` (CPU sürümü kuruluysa `torch.cuda.is_available()` False döner). Ayrıca `pip install onnx`.
2. **Veri 1 (gerçek + StyleGAN):** Kaggle `xhlulu/140k-real-and-fake-faces` indirilip `data/real_vs_fake/real-vs-fake/{train,valid,test}/{real,fake}` olacak şekilde açılır.
   `python make_subset.py --src ffhq --root data/real_vs_fake/real-vs-fake --out crops`
3. **Veri 2 (fiziksel saldırı):** Kaggle'da `mabdullahsajid/celeba-spoofing` veri seti bir Notebook'a **Add Input** ile eklenir, `kaggle_celeba_altkume.ipynb` içe aktarılıp **Run All** denir, çıkan `crops.zip` indirilip aynı `crops/` klasörüne açılır. Veri setini komple indirmeye gerek yoktur.
4. **(İsteğe bağlı) Kendi kameranızdan örnek:** `python topla.py --cls real` ve `python topla.py --cls physical` (İKİSİ AYNI KAMERAYLA, en az 150-200'er görüntü), sonra
   `python make_subset.py --src own --root own --out crops`
5. **Eğitim:** `python train.py --crops crops --epochs 12` (Windows'ta DataLoader hatası olursa `--workers 0`).
6. **Dışa aktarma:** `python export_onnx.py --weights s3.pth --margin 0.2 --threshold <çıktıdaki esik>`
7. `python prototip.py`

## Bilinen sınırlılıklar (raporda belirtilmeli)
- **Veri setleri dışındaki görsellerde genelleme zayıf.** Model az sayıda kaynakla (FFHQ, CelebA-Spoof, StyleGAN) eğitildi; farklı kamera, ekran ve ışıkta hatalar var. Kendi çekimlerle yapılan uyarlama genellemeyi değil, o ortama uyumu ölçer.
- **Animasyon / 3D / çizgi film yüzler kapsam dışı**; model bunları hiç görmedi.
- `saldiri_turu_dogrulugu_%` yorumlanamaz: fiziksel örnekler yalnızca CelebA-Spoof'tan, dijital örnekler yalnızca StyleGAN'dan geldiği için tür, kaynakla örtüşüyor.
- CelebA-Spoof'un `spoof` klasörü baskı/ekran dışında maske gibi türleri de içerebilir (tür etiketi kullanılmadı).
- Haar ile yüz bulunamayan örnekler (CelebA-Spoof'ta ~%15-25) eğitimde yok; prototip de yüz bulamazsa karar vermez.
- Eşik, doğrulama kümesinden (EER noktası) alınır. Test sonuçlarına bakarak eşiği değiştirmeyin.
- Dosya adlarında/klasör yollarında Türkçe karakter sorun değildir (görüntüler `imdecode` ile okunur). OpenCV **4.x** gerekir (`opencv-python<5`); 5.x Haar dosyalarını içermez.

## Veri, lisans ve etik
- CelebA-Spoof yalnızca **ticari olmayan araştırma** içindir; veri setini veya `crops/` klasörünü başkalarına dağıtmayın, herkes kendisi indirsin. Raporda orijinal makaleye atıf yapın (Zhang ve ark., ECCV 2020).
- `own/` klasörü gerçek kişi yüzleri içerir: **paylaşmayın**, GitHub'a koymayın. Yalnızca kendiniz veya rızası olan ekip arkadaşları çekilmeli.
- Arayüz yalnızca yerel çalışır (`share` kapalı), görüntüler diske kaydedilmez.
