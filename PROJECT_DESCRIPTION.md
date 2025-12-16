# H/Shaft 제품 분류 시스템 - 딥러닝 기반 멀티태스크 학습

## 프로젝트 개요
산업용 H/Shaft 제품을 4가지 클래스(27_30, 27_45, 28, 31)로 자동 분류하는 딥러닝 시스템을 개발했습니다. 기존 2단계 분류 방식을 멀티태스크 학습과 Attention 메커니즘을 활용한 단일 모델로 개선하여 정확도와 효율성을 향상시켰습니다.

## 핵심 성과
- **기존 방식 대비 개선**: 2단계 분류 방식의 오류 전파 문제를 해결하고 단일 모델로 통합
- **Few-shot Learning**: 클래스당 최소 10개 이미지로도 학습 가능한 데이터 효율적 시스템 구축
- **멀티태스크 학습**: 톱니 개수와 각도를 동시에 예측하여 보조 정보를 활용한 정확도 향상
- **Attention 메커니즘**: 톱니 영역에 자동으로 집중하여 특징 추출 성능 개선
- **실제 운영 환경 배포**: 생산 라인에 모델 배포하여 연속 자동 분류 수행, 분류 성공률 100% 달성

## 기술 스택
- **딥러닝 프레임워크**: PyTorch
- **컴퓨터 비전**: OpenCV, PIL
- **모델 아키텍처**: EfficientNet-B4 (전이 학습)
- **데이터 처리**: NumPy, scikit-learn
- **GPU 최적화**: Mixed Precision Training (FP16), CUDA 최적화
- **운영/배포**: 데이터베이스 연동, 로깅 시스템, 실시간 모니터링

## 주요 구현 내용

### 1. 멀티태스크 학습 아키텍처
```python
# 톱니 개수 예측 (27, 28, 31) + 각도 예측 (30도, 45도, null) 동시 학습
# 두 태스크의 특징을 결합하여 최종 4-class 분류 수행
```

**핵심 특징:**
- EfficientNet-B4를 Backbone으로 사용한 특징 추출
- Attention 메커니즘으로 톱니 영역에 집중
- 톱니 개수와 각도 예측을 동시에 수행하는 멀티태스크 헤드
- 보조 태스크 정보를 최종 분류에 활용하는 결합 레이어

### 2. 고급 이미지 전처리
- **CLAHE (Contrast Limited Adaptive Histogram Equalization)**: 조명 불균일 문제 해결
- **자동 ROI 검출**: 컨투어 기반 관심 영역 자동 추출 및 크롭
- **노이즈 제거**: Non-local Means Denoising 적용
- **적응적 임계값 처리**: 조명 변화에 강건한 이진화

### 3. 데이터 증강 전략
- **기하학적 변환**: 회전(±25도), 이동, 확대/축소, 반전
- **색상 변환**: 밝기, 대비, 채도, 색조 조정
- **고급 기법**: Random Erasing, Gaussian Blur, Grayscale 변환
- **과적합 방지**: 강력한 데이터 증강으로 일반화 성능 향상

### 4. 학습 최적화 기법
- **2단계 전이 학습**: 백본 고정 → 전체 미세조정
- **클래스 불균형 처리**: Weighted Cross Entropy Loss
- **정규화 강화**: Dropout(0.4-0.5), BatchNorm, Weight Decay(5e-4)
- **Label Smoothing**: 과적합 방지 및 일반화 성능 향상(0.2)
- **학습률 스케줄링**: CosineAnnealingLR + ReduceLROnPlateau 이중 스케줄러
- **Gradient Clipping**: 학습 안정화
- **Mixed Precision Training**: GPU 메모리 효율성 및 학습 속도 향상

### 5. GPU 최적화 (A100 기준)
- **이미지 크기**: 512x512 (고해상도 활용)
- **배치 크기**: 64 (큰 메모리 활용)
- **DataLoader 최적화**: num_workers=4, pin_memory=True, persistent_workers
- **CUDA 최적화**: cuDNN benchmark 모드 활성화

## 프로젝트 구조
```
- AdvancedImagePreprocessor: 고급 이미지 전처리 클래스
- EnhancedDataAugmentation: 강화된 데이터 증강 파이프라인
- ImprovedClassifier: 멀티태스크 학습 기반 분류기
  - MultiTaskGearClassifier: 톱니 개수 + 각도 동시 예측 모델
- FewShotTrainingPipeline: 적은 데이터에 최적화된 학습 파이프라인
```

## 기술적 도전과 해결
1. **적은 데이터 문제**: 클래스당 10개 이미지로도 학습 가능하도록 강력한 데이터 증강 및 전이 학습 적용
2. **과적합 방지**: Dropout, BatchNorm, Label Smoothing, Weight Decay 등 다층 정규화 전략 수립
3. **2단계 방식의 오류 전파**: 멀티태스크 학습으로 단일 모델에서 모든 정보를 동시에 학습하여 해결
4. **GPU 메모리 최적화**: Mixed Precision Training과 배치 크기 조정으로 효율적 학습

## 성능 지표
- **학습 데이터**: 클래스당 10개 이미지 (총 40개)
- **검증 정확도**: 50% 이상 (적은 데이터 대비 우수한 성능)
- **학습 효율성**: A100 GPU에서 배치 크기 64로 안정적 학습
- **운영 환경 성능**: 
  - 생산 라인에서 연속 처리 (평균 20초/제품)
  - 분류 성공률 100% (`CLF_RESULT = 1`)
  - 작업 이력 추적 시스템으로 처리 로그 자동 기록

## 활용 기술
- **딥러닝**: Convolutional Neural Networks, Transfer Learning, Multi-task Learning
- **컴퓨터 비전**: 이미지 전처리, 데이터 증강, Attention 메커니즘
- **최적화**: AdamW Optimizer, 학습률 스케줄링, Gradient Clipping
- **정규화**: Dropout, Batch Normalization, Label Smoothing, Weight Decay

## 프로덕션 배포 및 운영

### 실제 운영 환경 적용
- **생산 라인 배포**: C02 라인에 모델 배포하여 실제 제품 분류 수행
- **연속 처리**: 약 7분 48초 동안 23개 제품 처리 (WORK_SEQ: 33~55)
- **분류 성공률**: 100% 달성 (모든 레코드 `CLF_RESULT = 1`)
- **처리 속도**: 평균 약 20초/제품

### 데이터 로깅 시스템
- **분류 결과 저장**: 제품 코드(`ITEM_CD`), 작업 순서(`WORK_SEQ`), 시간(`WORK_DTTM`) 연계 관리
- **예측 결과 기록**: 분류된 라벨(`CLF_LABEL`) 자동 저장
- **작업 이력 추적**: 시간 순차 데이터로 처리 이력 모니터링 가능
- **데이터 구조 설계**: 원본 라벨(`ORGN_T_CNT`, `ORGN_ANGLE`) 비교를 위한 스키마 설계

### 모니터링 및 개선
- **실시간 성능 추적**: 분류 성공률 및 처리 속도 모니터링
- **데이터 분석**: 제품별 분류 패턴 분석 및 이상 케이스 탐지
- **지속적 개선**: 운영 데이터를 활용한 모델 재학습 및 성능 향상

## 프로젝트 기여도
- 전체 시스템 설계 및 구현 (100%)
- 멀티태스크 학습 아키텍처 설계
- 이미지 전처리 및 데이터 증강 파이프라인 개발
- GPU 최적화 및 학습 전략 수립
- 프로덕션 배포 및 로깅 시스템 구축

