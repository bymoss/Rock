import os
import matplotlib.pyplot as plt

# ==============================
# 경로 설정
# ==============================
train_dir = r"./data/train"

# 이미지 확장자 목록
image_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# ==============================
# 클래스별 이미지 개수 세기
# ==============================
class_counts = {}

for class_name in os.listdir(train_dir):
    class_path = os.path.join(train_dir, class_name)

    if os.path.isdir(class_path):
        count = 0
        for file_name in os.listdir(class_path):
            file_path = os.path.join(class_path, file_name)
            ext = os.path.splitext(file_name)[1].lower()

            if os.path.isfile(file_path) and ext in image_exts:
                count += 1

        class_counts[class_name] = count

# 이름순 정렬
class_counts = dict(sorted(class_counts.items()))

# ==============================
# 그래프 그리기
# ==============================
plt.figure(figsize=(10, 6))
bars = plt.bar(class_counts.keys(), class_counts.values())

plt.title("Train Class Distribution", fontsize=14)
plt.xlabel("Class", fontsize=12)
plt.ylabel("Number of Images", fontsize=12)
plt.xticks(rotation=45)
plt.grid(axis="y", linestyle="--", alpha=0.5)

# 막대 위에 수치 표시
for bar in bars:
    yval = bar.get_height()
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        yval + 1,
        int(yval),
        ha="center",
        va="bottom",
        fontsize=10
    )

plt.tight_layout()
plt.show()