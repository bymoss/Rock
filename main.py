import os
import random
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import albumentations as A

# =========================
# 경로 설정
# =========================
TRAIN_DIR = r"C:\Users\PC\PycharmProjects\dnf\data\train"
SAVE_DIR = r"/aug/aug_examples_ppt"

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
IMG_SIZE = 224

# =========================
# 발표용 시각화 강한 증강 설정
# =========================
ROTATE_LIMIT = 12              # ±12도 회전
BRIGHTNESS_LIMIT = 0.35        # 밝기 강하게
CONTRAST_LIMIT = 0.35          # 대비 강하게

# =========================
# 유틸 함수
# =========================
def find_all_images(train_dir):
    train_path = Path(train_dir)
    all_images = []

    for class_dir in train_path.iterdir():
        if class_dir.is_dir():
            for img_path in class_dir.iterdir():
                if img_path.suffix.lower() in IMG_EXTS:
                    all_images.append((class_dir.name, str(img_path)))

    return all_images


def load_image_rgb(img_path):
    img = cv2.imread(img_path)
    if img is None:
        raise ValueError(f"이미지를 읽을 수 없습니다: {img_path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def save_and_show_single(img, title, save_path):
    plt.figure(figsize=(6, 6))
    plt.imshow(img)
    plt.title(title, fontsize=13)
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.show()


# =========================
# 발표용 transform
# =========================
resize_tf = A.Compose([
    A.Resize(IMG_SIZE, IMG_SIZE)
])

rotate_tf = A.ReplayCompose([
    A.Resize(IMG_SIZE, IMG_SIZE),
    A.Rotate(
        limit=ROTATE_LIMIT,
        border_mode=cv2.BORDER_CONSTANT,
        value=(0, 0, 0),
        p=1.0
    )
])

hflip_tf = A.Compose([
    A.Resize(IMG_SIZE, IMG_SIZE),
    A.HorizontalFlip(p=1.0)
])

bc_tf = A.ReplayCompose([
    A.Resize(IMG_SIZE, IMG_SIZE),
    A.RandomBrightnessContrast(
        brightness_limit=BRIGHTNESS_LIMIT,
        contrast_limit=CONTRAST_LIMIT,
        p=1.0
    )
])


# =========================
# 메인
# =========================
def main():
    os.makedirs(SAVE_DIR, exist_ok=True)

    all_images = find_all_images(TRAIN_DIR)
    if not all_images:
        raise ValueError(f"'{TRAIN_DIR}' 안에서 이미지를 찾지 못했습니다.")

    class_name, img_path = random.choice(all_images)
    file_name = Path(img_path).name
    stem_name = Path(img_path).stem

    print(f"[선택 클래스] {class_name}")
    print(f"[선택 이미지] {img_path}")

    original = load_image_rgb(img_path)

    # 원본
    original_img = resize_tf(image=original)["image"]

    # 회전
    rotate_result = rotate_tf(image=original)
    rotate_img = rotate_result["image"]

    rotate_angle = None
    for t in rotate_result["replay"]["transforms"]:
        if t["__class_fullname__"].endswith("Rotate"):
            if t.get("params") is not None:
                rotate_angle = t["params"].get("angle", None)

    # 좌우반전
    hflip_img = hflip_tf(image=original)["image"]

    # 밝기/대비 강하게
    bc_result = bc_tf(image=original)
    bc_img = bc_result["image"]

    alpha = None
    beta = None
    for t in bc_result["replay"]["transforms"]:
        if t["__class_fullname__"].endswith("RandomBrightnessContrast"):
            if t.get("params") is not None:
                alpha = t["params"].get("alpha", None)
                beta = t["params"].get("beta", None)

    # 저장 경로
    original_save = os.path.join(SAVE_DIR, f"{class_name}_{stem_name}_original.png")
    rotate_save = os.path.join(SAVE_DIR, f"{class_name}_{stem_name}_rotate.png")
    hflip_save = os.path.join(SAVE_DIR, f"{class_name}_{stem_name}_horizontal_flip.png")
    bc_save = os.path.join(SAVE_DIR, f"{class_name}_{stem_name}_brightness_contrast_strong.png")

    # 출력/저장
    save_and_show_single(
        original_img,
        title="[Original]",
        save_path=original_save
    )

    rotate_title = "[Rotate Example]\nvisualization only"
    if rotate_angle is not None:
        rotate_title += f"\nangle={rotate_angle:.2f}°"

    save_and_show_single(
        rotate_img,
        title=rotate_title,
        save_path=rotate_save
    )

    save_and_show_single(
        hflip_img,
        title="[Horizontal Flip Example]\nvisualization only",
        save_path=hflip_save
    )

    bc_title = "[Brightness / Contrast Example]\nvisualization only"
    if alpha is not None and beta is not None:
        bc_title += f"\nalpha={alpha:.3f}, beta={beta:.3f}"

    save_and_show_single(
        bc_img,
        title=bc_title,
        save_path=bc_save
    )

    print("\n저장 완료:")
    print(original_save)
    print(rotate_save)
    print(hflip_save)
    print(bc_save)


if __name__ == "__main__":
    main()