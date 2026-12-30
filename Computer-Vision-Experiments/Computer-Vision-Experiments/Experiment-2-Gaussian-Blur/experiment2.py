import cv2
import matplotlib.pyplot as plt

image = cv2.imread("image.jpg")

if image is None:
    print("Image not found")
else:
    blur = cv2.GaussianBlur(image, (7, 7), 0)

    plt.subplot(1, 2, 1)
    plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    plt.title("Original Image")
    plt.axis("off")

    plt.subplot(1, 2, 2)
    plt.imshow(cv2.cvtColor(blur, cv2.COLOR_BGR2RGB))
    plt.title("Gaussian Blur")
    plt.axis("off")

    plt.show()
