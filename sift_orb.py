import cv2
import os
os.makedirs("outputs/sift_orb", exist_ok=True)

image_paths = [
    "images/image_1.jpg",
    "images/image_2.jpg",
    "images/image_3.webp",
    "images/image_4.jpg",
    "images/image_5.jpg",
    "images/image_6.jpg"
]
sift = cv2.SIFT_create()
orb = cv2.ORB_create()

for i, path in enumerate(image_paths, start=1):
    img = cv2.imread(path)
    if img is None:
        print(f"Image {i} could not be loaded")
        continue
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    sift_keypoints, sift_descriptors = (
        sift.detectAndCompute(gray, None)
    )
    sift_image = cv2.drawKeypoints(
        img,
        sift_keypoints,
        None,
        flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS
    )
    orb_keypoints, orb_descriptors = (
        orb.detectAndCompute(gray, None)
    )
    orb_image = cv2.drawKeypoints(
        img,
        orb_keypoints,
        None,
        color=(0, 255, 0)
    )
    cv2.imwrite(
        f"outputs/sift_orb/sift_{i}.jpg", sift_image
    )

    cv2.imwrite(
        f"outputs/sift_orb/orb_{i}.jpg", orb_image
    )
    if sift_descriptors is not None:
        cv2.imwrite(
            f"outputs/sift_orb/sift_keypoints_{i}.jpg",
            sift_image
        )

    print(f"\nImage {i}")

    print("SIFT keypoints:", len(sift_keypoints))

    if sift_descriptors is not None:
        print("SIFT descriptor shape:", sift_descriptors.shape)
    else:
        print("No SIFT descriptors found")

    print("ORB keypoints:", len(orb_keypoints))

    if orb_descriptors is not None:
        print("ORB descriptor shape:", orb_descriptors.shape)
    else:
        print("No ORB descriptors found")
    cv2.imshow("Original Image", img)
    cv2.imshow("SIFT Features", sift_image)
    cv2.imshow("ORB Features", orb_image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

print("SIFT and ORB feature extraction completed!")
