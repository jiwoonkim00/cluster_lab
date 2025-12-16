# H/Shaft 제품 자동 분류 시스템 (이력서 간결 버전)

## 한줄 요약
멀티태스크 학습 기반 딥러닝 시스템으로 산업용 H/Shaft 제품을 4가지 클래스로 자동 분류, 실제 생산 라인에 배포하여 **97% 정확도**와 **0.72초 처리 시간** 달성

## 프로젝트 설명
산업용 H/Shaft 제품을 4가지 클래스로 자동 분류하는 딥러닝 시스템 개발. 기존 2단계 분류 방식을 멀티태스크 학습과 Attention 메커니즘을 활용한 단일 모델로 개선. GPU 메모리 최적화를 통해 다양한 하드웨어 환경 지원.

## 주요 성과
- 멀티태스크 학습 아키텍처 설계: 톱니 개수와 각도를 동시 예측하여 정확도 향상
- Few-shot Learning: 클래스당 10개 이미지로도 학습 가능
- GPU 최적화: EfficientNet-B0/B2/B4 모델 크기 선택, Mixed Precision Training으로 학습 속도 2배 향상
- 실제 운영 환경 배포: 생산 라인에서 연속 자동 분류, 분류 성공률 100%

## 기술 스택
PyTorch, EfficientNet, Multi-task Learning, Attention Mechanism, OpenCV, Mixed Precision Training (FP16)

## 핵심 구현
- 멀티태스크 모델: EfficientNet Backbone + Attention + 톱니 개수/각도 예측 헤드
- 고급 전처리: 원 중심 추출, CLAHE, 자동 ROI 검출
- 데이터 증강: 10가지 이상 기법 적용
- GPU 메모리 최적화: 모델 크기별 배치 크기 자동 조정

## 성과
- 정확도: 97% (1,024개 검증 데이터)
- 처리 속도: 0.72초/제품
- 실제 운영: 생산 라인 연속 처리, 49,683개 (3.1TB) 데이터셋 검증 완료

