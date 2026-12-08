import cv2
import numpy as np
import matplotlib.pyplot as plt


def region_of_interest(img):
    h, w = img.shape[:2]

    polygon = np.array([
        [
            (int(0.02 * w), h),
            (int(0.40 * w), int(0.55 * h)),
            (int(0.60 * w), int(0.55 * h)),
            (int(0.98 * w), h),
        ]
    ])

    mask = np.zeros_like(img)
    cv2.fillPoly(mask, polygon, 255)
    return cv2.bitwise_and(img, mask)


def draw_lines(img, lines):
    if lines is None:
        return img

    line_img = np.zeros_like(img)
    for line in lines:
        x1, y1, x2, y2 = line[0]
        cv2.line(line_img, (x1, y1), (x2, y2), (255, 0, 0), 5)

    return cv2.addWeighted(img, 0.8, line_img, 1, 1)


def detect_lanes(image_path, save_path="lane_result.png"):
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Image not found: {image_path}")

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # 1. Grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # 2. Gaussian blur
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    # 3. Canny edge detection
    edges = cv2.Canny(blur, 50, 150)

    # 4. Region of Interest (ROI) mask
    cropped = region_of_interest(edges)

    # 5. Probabilistic Hough Transform
    lines = cv2.HoughLinesP(
        cropped,
        rho=2,
        theta=np.pi / 180,
        threshold=50,
        minLineLength=50,
        maxLineGap=150,
    )

    # 6. Overlay detected lines
    lane_img = draw_lines(img_rgb, lines)

    # Plot and save result
    plt.figure(figsize=(16, 6))
    plt.subplot(1, 3, 1)
    plt.title("Original")
    plt.imshow(img_rgb)
    plt.axis("off")

    plt.subplot(1, 3, 2)
    plt.title("Edges (ROI)")
    plt.imshow(cropped, cmap="gray")
    plt.axis("off")

    plt.subplot(1, 3, 3)
    plt.title("Detected Lanes")
    plt.imshow(lane_img)
    plt.axis("off")

    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    print(f"Saved result to {save_path}")
    plt.close()


if __name__ == "__main__":
    IMAGE_PATH = "path/to/bdd100k/images/10k/val/sample.jpg"
    detect_lanes(IMAGE_PATH)
