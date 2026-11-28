
import cv2
import os

# Create output folder
os.makedirs("outputs/thresholding", exist_ok=True)

image_paths = [
    "images/image_1.jpg",
    "images/image_2.jpg",
    "images/image_3.webp",
    "images/image_4.jpg",
    "images/image_5.jpg",
    "images/image_6.jpg"
]

for i, path in enumerate(image_paths, start=1):

    # Read image
    img = cv2.imread(path)

    if img is None:
        print(f"Image {i} could not be loaded")
        continue

    # Convert to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # ---------------- OTSU THRESHOLDING ----------------

    otsu_value, otsu = cv2.threshold(
        gray,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    # ---------------- ADAPTIVE THRESHOLDING ----------------

    adaptive = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        11,
        2
    )

    # Save results
    cv2.imwrite(
        f"outputs/thresholding/otsu_{i}.jpg", otsu
    )

    cv2.imwrite(
        f"outputs/thresholding/adaptive_{i}.jpg",
        adaptive
    )

    print(f"Image {i}: Otsu threshold = {otsu_value}")
    print(f"Image {i}: Thresholding completed")

    # Display results
    cv2.imshow("Original Image", img)
    cv2.imshow("Otsu Thresholding", otsu)
    cv2.imshow("Adaptive Thresholding", adaptive)

    cv2.waitKey(0)
    cv2.destroyAllWindows()

print("Defect segmentation completed!")
