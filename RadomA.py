import os
import random
from pathlib import Path

import cv2
import numpy as np
import matplotlib.pyplot as plt

# =========================
# 경로 설정
# =========================
TRAIN_DIR = r"C:\Users\PC\PycharmProjects\dnf\data\train"
SAVE_DIR = r"/aug/aug_examples_single"

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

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


def resize_image(img, size=224):
    return cv2.resize(img, (size, size))


def horizontal_flip(img):
    return cv2.flip(img, 1)


def vertical_flip(img):
    return cv2.flip(img, 0)


def random_brightness_contrast(img, brightness_limit=0.25, contrast_limit=0.25):
    img = img.astype(np.float32)
    alpha = 1.0 + random.uniform(-contrast_limit, contrast_limit)   # contrast
    beta = 255.0 * random.uniform(-brightness_limit, brightness_limit)  # brightness
    out = img * alpha + beta
    out = np.clip(out, 0, 255).astype(np.uint8)
    return out


def save_and_show_single_image(img, title, save_path):
    plt.figure(figsize=(5, 5))
    plt.imshow(img)
    plt.title(title, fontsize=12)
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.show()


# =========================
# 메인
# =========================
def main():
    os.makedirs(SAVE_DIR, exist_ok=True)

    all_images = find_all_images(TRAIN_DIR)
    if not all_images:
        raise ValueError(f"'{TRAIN_DIR}' 안에서 이미지를 찾지 못했습니다.")

    # 랜덤 이미지 1장 선택
    class_name, img_path = random.choice(all_images)
    file_name = Path(img_path).name
    stem_name = Path(img_path).stem

    print(f"[선택된 클래스] {class_name}")
    print(f"[선택된 이미지] {img_path}")

    # 원본 로드 및 resize
    original = load_image_rgb(img_path)
    original = resize_image(original, size=224)

    # 증강 이미지 생성
    hflip_img = horizontal_flip(original)
    vflip_img = vertical_flip(original)
    bc_img = random_brightness_contrast(original)

    # 저장 경로
    original_save = os.path.join(SAVE_DIR, f"{class_name}_{stem_name}_original.png")
    hflip_save = os.path.join(SAVE_DIR, f"{class_name}_{stem_name}_horizontal_flip.png")
    vflip_save = os.path.join(SAVE_DIR, f"{class_name}_{stem_name}_vertical_flip.png")
    bc_save = os.path.join(SAVE_DIR, f"{class_name}_{stem_name}_brightness_contrast.png")

    # 각각 따로 저장 및 출력
    save_and_show_single_image(
        original,
        title=f"[Original]\nClass: {class_name} | File: {file_name}",
        save_path=original_save
    )

    save_and_show_single_image(
        hflip_img,
        title=f"[Horizontal Flip Example]\nClass: {class_name} | File: {file_name}",
        save_path=hflip_save
    )

    save_and_show_single_image(
        vflip_img,
        title=f"[Vertical Flip Example]\nClass: {class_name} | File: {file_name}",
        save_path=vflip_save
    )

    save_and_show_single_image(
        bc_img,
        title=f"[Brightness/Contrast Example]\nClass: {class_name} | File: {file_name}",
        save_path=bc_save
    )

    print("\n저장 완료:")
    print(original_save)
    print(hflip_save)
    print(vflip_save)
    print(bc_save)


if __name__ == "__main__":
    main()