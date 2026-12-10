import cv2

# Görseli oku
img = cv2.imread("witcher.jpg")

# print(img.shape)
# print(img.dtype)
# print(img[195, 345])
# print(img[375,395])
# print(img[50, 50])

# cv2.imwrite("kopya.png", img)

b, g, r = cv2.split(img)
tekrar = cv2.merge([b, g, r])
rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
# plt.imshow(img)

# Görselin bulunup bulunmadığını kontrol et
if img is None:
    print("Hata: 'witcher.jpg' dosyası bulunamadı. Dosya yolunu veya adını kontrol edin.")
else:
    print("Dosya Bulundu")
    cv2.imshow("Geralt", img)
    cv2.waitKey(0)  # 'K' harfi büyük olmalı
    cv2.destroyAllWindows()
