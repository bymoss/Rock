from main import Config
import torch
import os
from pathlib import Path

# 현재 스크립트의 디렉토리를 기준으로 모델 파일 경로 설정
current_dir = os.path.dirname(os.path.abspath(__file__))
model_dir = Path(current_dir) / 'models'

# vit_large_patch16_224 모델 파일들만 필터링
model_files = [f for f in model_dir.glob('rock_classifier_vit_large_patch16_224_*.pth')]
if not model_files:
    raise FileNotFoundError("저장된 ViT 모델 파일을 찾을 수 없습니다.")

# 점수가 가장 높은 모델 선택
best_model = max(model_files, key=lambda x: float(x.stem.split('_score')[-1]))
print(f"\n사용할 모델: {best_model}")
print(f"모델 점수: {best_model.stem.split('_score')[-1]}")

checkpoint = torch.load(best_model)
print(checkpoint.keys())
print(checkpoint.get('model_name', 'no model_name'))