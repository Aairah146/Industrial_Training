import cv2
import os
os.makedirs("outputs/morphology", exist_ok=True)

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
    _, binary = cv2.threshold(
        gray, 0, 255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT, (3, 3)
    )
    opening = cv2.morphologyEx(
        binary, cv2.MORPH_OPEN, kernel
    )
    closing = cv2.morphologyEx(
        binary, cv2.MORPH_CLOSE, kernel
    )
    cv2.imwrite(
        f"outputs/morphology/binary_{i}.jpg", binary
    )

    cv2.imwrite(
        f"outputs/morphology/opening_{i}.jpg", opening
    )

    cv2.imwrite(
        f"outputs/morphology/closing_{i}.jpg", closing
    )

    print(f"Image {i}: Morphology completed")
    cv2.imshow("Original Image", img)
    cv2.imshow("Binary Mask", binary)
    cv2.imshow("Opening", opening)
    cv2.imshow("Closing", closing)

    cv2.waitKey(0)
    cv2.destroyAllWindows()

print("Morphological processing completed!")
