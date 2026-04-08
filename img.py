import cv2
import numpy as np
import os
import matplotlib.pyplot as plt

def generate_mixup_image(image1_path, image2_path, alpha=0.4, target_size=(224, 224)):


    # 1. 이미지 로드
    if not os.path.exists(image1_path) or not os.path.exists(image2_path):
        print("Error: 이미지 경로를 확인해 주세요.")
        return None, None

    img1 = cv2.imread(image1_path)
    img2 = cv2.imread(image2_path)

    # 2. 이미지 크기 맞추기 (Mixup을 위해서는 두 이미지의 크기가 같아야 합니다.)
    img1 = cv2.resize(img1, target_size)
    img2 = cv2.resize(img2, target_size)

    # 3. 데이터 타입 변환 (연산을 위해 float32로 변환하고 0~1 사이 값으로 정규화)
    # uint8 상태에서 더하면 255를 넘어가 값이 왜곡됩니다.
    img1_float = img1.astype(np.float32) / 255.0
    img2_float = img2.astype(np.float32) / 255.0

    # 4. 혼합 비율 lambda(λ) 추출 (Beta 분포 사용)
    # alpha 값이 클수록 0.5에 가까운 값이 나올 확률이 높고, 작을수록 0이나 1에 가까운 값이 나옵니다.
    lam = np.random.beta(alpha, alpha)

    # 5. Mixup 공식 적용: I_mix = λ * I_1 + (1 - λ) * I_2
    mixed_img_float = (lam * img1_float) + ((1 - lam) * img2_float)

    # 6. 다시 이미지 형식(uint8)으로 복원
    mixed_image = (mixed_img_float * 255.0).astype(np.uint8)

    return mixed_image, lam


# ==========================================
# 사용 예시
# ==========================================
if __name__ == "__main__":
    # [수정 필요] 본인의 이미지 파일 경로를 입력해 주세요.
    # 예: "C:/Users/Name/Documents/rock1.jpg"
    image_path_1 = "data/train/Andesite/TRAIN_00000.jpg"
    image_path_2 = "data/train/Etc/TRAIN_00079.jpg"

    # Mixup 파라미터 설정
    ALPHA = 0.6  # 섞이는 정도를 조절 (0.4~1.0 사이 추천)
    SIZE = (300, 300)  # 결과 이미지 크기

    # Mixup 이미지 생성
    mixed_res, lam_val = generate_mixup_image(image_path_1, image_path_2, alpha=ALPHA, target_size=SIZE)

    if mixed_res is not None:
        print(f"✅ Mixup 완료! (첫 번째 이미지 비율: {lam_val:.2f})")

        # 원본 이미지들도 시각화를 위해 크기 조정
        img1_raw = cv2.resize(cv2.imread(image_path_1), SIZE)
        img2_raw = cv2.resize(cv2.imread(image_path_2), SIZE)

        # 세 장의 이미지를 가로로 이어붙여서 비교
        # (원본1, 원본2, Mixup결과)
        combined_view = np.hstack((img1_raw, img2_raw, mixed_res))
        combined_view_rgb = cv2.cvtColor(combined_view, cv2.COLOR_BGR2RGB)
        # 결과 화면에 표시
        plt.figure(figsize=(10, 5))
        plt.imshow(combined_view_rgb)
        plt.axis('off')  # 지저분한 축(숫자) 눈금 숨기기
        plt.title(f"Mixup Result (lam={lam_val:.2f})")
        plt.show()

        # (선택 사항) 파일로 저장하고 싶다면 아래 주석을 해제하세요.
        cv2.imwrite("mixup_result.jpg", mixed_res)
        print("saved as mixup_result.jpg")