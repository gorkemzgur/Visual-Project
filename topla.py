"""Webcam'den örnek toplar (kendi çekimlerinizi eğitime/teste eklemek için).

    python topla.py --cls real        -> own/real/      GERÇEK yüz: yalnızca kendiniz veya rızası olan ekip arkadaşı
    python topla.py --cls physical    -> own/physical/  SALDIRI: ekranda / kağıtta açık bir yüz fotoğrafını kameraya tutun
                                                        (veri setindeki yüzleri kullanın, başkasının fotoğrafını değil)
Tuşlar: BOŞLUK = kaydet | A = otomatik kayıt aç/kapat (0,5 sn'de bir) | Q = çık

İpuçları: ışığı, mesafeyi, açıyı ve (saldırı için) ekranı/telefonu/kağıdı sık değiştirin; yüz kareyi dolduracak kadar büyük olsun.
Hedef: her sınıftan en az 150-200 görüntü. İkisini de AYNI kamerayla çekin, yoksa model "bu kamera = saldırı" diye öğrenir.
"""
import argparse
import os
import time

import cv2
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--cls", choices=["real", "physical"], required=True)
ap.add_argument("--out", default="own")
ap.add_argument("--cam", type=int, default=0)
a = ap.parse_args()

d = os.path.join(a.out, a.cls)
os.makedirs(d, exist_ok=True)
cap = cv2.VideoCapture(a.cam)
count, auto, last = len(os.listdir(d)), False, 0.0
stamp = time.strftime("%Y%m%d_%H%M%S")  # dosya adı sırası = çekim sırası (bölme buna göre yapılır)
while True:
    ok, frame = cap.read()
    if not ok:
        print("Kamera okunamadı")
        break
    key = cv2.waitKey(1) & 0xFF
    save = key == 32 or (auto and time.time() - last > 0.5)
    if save:
        cv2.imencode(".jpg", frame)[1].tofile(os.path.join(d, f"{stamp}_{count:05d}.jpg"))
        count, last = count + 1, time.time()
    if key == ord("a"):
        auto = not auto
    if key == ord("q"):
        break
    view = frame.copy()
    cv2.putText(view, f"{a.cls}: {count} kayit | otomatik: {'ACIK' if auto else 'kapali'}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    cv2.imshow("topla (BOSLUK kaydet, A otomatik, Q cik)", view)
cap.release()
cv2.destroyAllWindows()
print(f"{count} görüntü: {d}")
