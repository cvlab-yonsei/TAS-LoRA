from timm.optim import create_optimizer
import timm
import torch

# 모델 생성
model = timm.create_model('resnet34', pretrained=False)

# 파라미터를 두 그룹으로 분리
group1_params = []
group2_params = []

for name, param in model.named_parameters():
    if 'layer1' in name or 'layer2' in name:  # 예시로 layer1과 layer2를 첫 번째 그룹으로 설정
        group1_params.append(param)
    else:
        group2_params.append(param)

# 파라미터 그룹 설정
param_groups = [
    {'params': group1_params, 'lr': 0.001},
    {'params': group2_params, 'lr': 0.0001}
]

# timm.create_optimizer 사용하여 optimizer 생성
optimizer = create_optimizer(
    args = None,
    model = param_groups
)

# optimizer 정보 출력
print(optimizer)