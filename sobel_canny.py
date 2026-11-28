
import cv2
import os
os.makedirs("outputs/sobel_canny", exist_ok=True)
image_paths = [
    "images/image_1.jpg",
    "images/image_2.jpg",
    "images/image_3.webp",
    "images/image_4.jpg",
    "images/image_5.jpg",
    "images/image_6.jpg"
]

for i, path in enumerate(image_paths, start=1):
    img = cv2.imread(path)
    if img is None:
        print(f"Image {i} could not be loaded")
        continue
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    sobel_x = cv2.Sobel(
        gray, cv2.CV_64F, 1, 0, ksize=3
    )
    sobel_y = cv2.Sobel(
        gray, cv2.CV_64F, 0, 1, ksize=3
    )
    sobel = cv2.magnitude(sobel_x, sobel_y)
    sobel = cv2.convertScaleAbs(sobel)
    canny = cv2.Canny(gray, 100, 200)
    cv2.imwrite(
        f"outputs/sobel_canny/sobel_{i}.jpg", sobel
    )
    cv2.imwrite(
        f"outputs/sobel_canny/canny_{i}.jpg", canny
    )

    print(f"Image {i}: Sobel and Canny completed")
    cv2.imshow("Original Image", img)
    cv2.imshow("Sobel Edge Detection", sobel)
    cv2.imshow("Canny Edge Detection", canny)

    cv2.waitKey(0)
    cv2.destroyAllWindows()

print("Sobel and Canny processing completed!")
