# 핵심 코드 요약 - 이력서용

## 1. 멀티태스크 학습 모델 아키텍처

```python
class MultiTaskGearClassifier(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone
        
        # Attention 메커니즘 (톱니 영역 집중)
        self.attention = nn.Sequential(
            nn.Conv2d(num_features, num_features // 4, 1),
            nn.ReLU(),
            nn.Conv2d(num_features // 4, 1, 1),
            nn.Sigmoid()
        )
        
        # Task 1: 톱니 개수 분류 (27, 28, 31)
        self.teeth_count_head = nn.Sequential(
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(256, 3)
        )
        
        # Task 2: 각도 분류 (30도, 45도, null)
        self.angle_head = nn.Sequential(
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(256, 3)
        )
        
        # 최종 4-class 분류 (특징 + 톱니개수 + 각도 결합)
        self.final_classifier = nn.Sequential(
            nn.Linear(512 + 3 + 3, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(256, 4)
        )
    
    def forward(self, x):
        # Backbone 특징 추출
        features = self.backbone.features(x)
        
        # Attention 적용
        attention_map = self.attention(features)
        attended_features = features * attention_map
        
        # Global pooling
        pooled = nn.functional.adaptive_avg_pool2d(attended_features, (1, 1))
        pooled = pooled.view(pooled.size(0), -1)
        
        # 공통 특징 추출
        common_features = self.feature_extractor(pooled)
        
        # 멀티태스크 예측
        teeth_count_logits = self.teeth_count_head(common_features)
        angle_logits = self.angle_head(common_features)
        
        # 최종 분류 (특징 + 두 태스크 결과 결합)
        combined = torch.cat([common_features, 
                             torch.softmax(teeth_count_logits, dim=1),
                             torch.softmax(angle_logits, dim=1)], dim=1)
        final_logits = self.final_classifier(combined)
        
        return final_logits
```

## 2. 고급 이미지 전처리

```python
class AdvancedImagePreprocessor:
    def preprocess(self, image_path):
        # 1. CLAHE를 통한 조명 균일화
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        v_clahe = clahe.apply(v)
        
        # 2. 노이즈 제거
        denoised = cv2.fastNlMeansDenoising(gray, None, 10, 7, 21)
        
        # 3. 적응적 임계값을 통한 이진화
        adaptive_thresh = cv2.adaptiveThreshold(
            denoised, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
            cv2.THRESH_BINARY, 11, 2
        )
        
        # 4. ROI 자동 검출 및 크롭
        contours, _ = cv2.findContours(adaptive_thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        main_contour = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(main_contour)
        
        # 5. 리사이즈 및 중앙 정렬
        # ... (비율 유지하며 512x512로 변환)
```

## 3. 멀티태스크 학습 손실 함수

```python
def _train_pytorch_multitask(self, ...):
    # 멀티태스크 손실 함수
    criterion_final = nn.CrossEntropyLoss(weight=final_weights, label_smoothing=0.2)
    criterion_teeth = nn.CrossEntropyLoss(weight=teeth_weights, label_smoothing=0.15)
    criterion_angle = nn.CrossEntropyLoss(weight=angle_weights, label_smoothing=0.15)
    
    # Forward pass
    outputs = model(batch_imgs, return_details=True)
    
    # 각 태스크별 손실 계산
    loss_final = criterion_final(outputs['final'], batch_final)
    loss_teeth = criterion_teeth(outputs['teeth_count'], batch_teeth)
    loss_angle = criterion_angle(outputs['angle'], batch_angle)
    
    # 가중치 결합 (최종 분류에 더 집중)
    loss = loss_final + 0.3 * loss_teeth + 0.3 * loss_angle
    
    # Backward pass with gradient clipping
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    optimizer.step()
```

## 4. GPU 최적화 (Mixed Precision Training)

```python
# Mixed Precision Training 지원
use_amp = torch.cuda.is_available() and hasattr(torch.cuda, 'amp')
scaler = torch.cuda.amp.GradScaler() if use_amp else None

# 학습 루프
if use_amp:
    with torch.cuda.amp.autocast():
        outputs = model(batch_imgs, return_details=True)
        loss = compute_multitask_loss(outputs, targets)
    
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    scaler.step(optimizer)
    scaler.update()
```

## 5. 데이터 증강 파이프라인

```python
class EnhancedDataAugmentation:
    def _create_transform_pipeline(self):
        return transforms.Compose([
            transforms.RandomRotation(degrees=25),
            transforms.RandomAffine(degrees=0, translate=(0.2, 0.2), scale=(0.85, 1.15)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.4),
            transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.3, hue=0.15),
            transforms.RandomGrayscale(p=0.15),
            transforms.RandomApply([transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0))], p=0.3),
            transforms.ToTensor(),
            transforms.RandomApply([transforms.RandomErasing(p=0.5, scale=(0.02, 0.1))], p=0.2),
        ])
```

## 6. 2단계 전이 학습 전략

```python
# 1단계: 백본 고정 (Feature Extractor & Head만 학습)
for param in model.backbone.features.parameters():
    param.requires_grad = False

optimizer = optim.AdamW(
    [p for p in model.parameters() if p.requires_grad],
    lr=5e-3,  # 높은 학습률로 빠른 학습
    weight_decay=5e-4
)

# 2단계: 전체 미세조정
for param in model.parameters():
    param.requires_grad = True

optimizer = optim.AdamW(
    model.parameters(),
    lr=1e-3,  # 안정적인 미세조정 학습률
    weight_decay=5e-4
)

# 이중 학습률 스케줄러
scheduler_plateau = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=10)
scheduler_cosine = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
```

## 주요 기술 포인트

1. **멀티태스크 학습**: 톱니 개수와 각도를 동시에 예측하여 보조 정보 활용
2. **Attention 메커니즘**: 톱니 영역에 자동 집중
3. **고급 전처리**: CLAHE, 자동 ROI 검출, 노이즈 제거
4. **정규화 강화**: Dropout(0.4-0.5), BatchNorm, Label Smoothing(0.2), Weight Decay(5e-4)
5. **GPU 최적화**: Mixed Precision Training, 배치 크기 64, DataLoader 최적화
6. **학습 전략**: 2단계 전이 학습, 이중 학습률 스케줄러, Gradient Clipping


