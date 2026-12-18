# Boxing Action Recognition
### Video-based Human Action Recognition Using 3D Pose Estimation

**Author:** 황윤정  
**Student ID:** 20256149  
**Course:** 인공지능과 머신러닝 (03분반)

MediaPipe 3D Pose Keypoints를 활용하여 권투 동작을 공격(Attack), 방어(Defense), 회피(Evasion) 세 가지 클래스로 분류하는 프로젝트입니다.

**Pipeline**

Video → MediaPipe Pose Estimation → 3D Keypoints → Post-processing → Dataset → LSTM Classifier → Prediction

## 1. Action Classes

| Class | Sub-actions |
|---|---|
| Attack | Jab, Uppercut |
| Defense | High Guard, Parry |
| Evasion | Ducking, Pull |

6가지 세부 동작을 3개의 상위 클래스로 분류합니다.

## 2. Environment

- Python 3.9
- PyTorch
- MediaPipe
- OpenCV
- NumPy
- Pandas
- Scikit-learn
- Matplotlib

### Installation

```bash
pip install -r requirements.txt
```

## 3. Project Structure

```text
Boxing-Action-Recognition/
│
├── checkpoints/
│   ├── exp0_baseline/
│   ├── exp1_longer_clips/
│   ├── exp1_sg_height/
│   ├── exp2_velocity/
│   ├── exp3_sg_velocity/
│   ├── exp4_more_people_pos/
│   ├── exp4_more_people_vel/
│   ├── exp5_lstm_vel/
│   └── exp6_lstm_flip/
│
├── data/
│   ├── dataset/
│   │   ├── none/
│   │   └── sg_height/
│   │
│   ├── raw_keypoints/
│   ├── test_keypoints/
│   ├── demo_keypoints/
│   ├── demo_list.csv
│   └── sources.csv
│
├── results/
│   ├── experiments.csv
│   ├── exp0_baseline/
│   ├── exp1_longer_clips/
│   ├── exp1_sg_height/
│   ├── exp2_velocity/
│   ├── exp3_sg_velocity/
│   ├── exp4_more_people_pos/
│   ├── exp4_more_people_vel/
│   ├── exp5_lstm_vel/
│   ├── exp6_lstm_flip/
│   └── pose_visualization/
│
├── scripts/
│   ├── common.py
│   ├── models.py
│   ├── p1_create_raw_keypoints.py
│   ├── p1_2_post_processing.py
│   ├── p2_create_dataset.py
│   ├── p3_train_mlp.py
│   ├── p4_predict.py
│   ├── visualize_pose.py
│   └── visualize_position_velocity.py
│
├── utils/
│   └── __init__.py
│
├── .gitignore
├── README.md
└── requirements.txt
```

## 4. Dataset

### Data Collection

- Training / Validation: YouTube boxing tutorial videos
- Test: Training 및 Validation에 사용하지 않은 별도 인물의 영상
- Pose Estimation: MediaPipe BlazePose
- Keypoints: 33 body landmarks × 3 coordinates (x, y, z)

원본 동영상은 저작권 및 개인정보 문제로 GitHub에 업로드하지 않았으며, 추출된 Keypoints 데이터를 활용합니다.

### Dataset Configuration

- Sequence Length: 30 frames
- Input Shape: (N, 30, 99)
- Classes: 3 (Attack, Defense, Evasion)
- Data Split: Training / Validation / Test

동일한 원본 영상에서 추출된 시퀀스가 학습 데이터와 테스트 데이터에 중복되지 않도록 분리했습니다.

## 5. Models & Experiments

초기 MLP 모델에서 시작하여 데이터 전처리와 모델 구조를 단계적으로 변경하며 성능을 비교했습니다.

| Experiment | Method |
|---|---|
| Exp 0 | MLP Baseline |
| Exp 1 | Longer Clips / SG Height |
| Exp 2 | Velocity Input |
| Exp 3 | Savitzky-Golay Filtering |
| Exp 4 | Additional Training Subjects |
| Exp 5 | LSTM with Velocity |
| Exp 6 | LSTM with Flip Augmentation |

### Final Model

- Architecture: LSTM
- Hidden Size: 64
- Optimizer: Adam
- Learning Rate: 0.001
- Batch Size: 16
- Epochs: 30
- Input: 30 frames × 99 features

## 6. Results & Evaluation

최종 모델의 성능을 검증 데이터와 테스트 데이터에서 평가했습니다.

| Metric | Result |
|---|---:|
| Validation Accuracy | 0.422 ± 0.019 |
| Test Accuracy | 0.392 ± 0.094 |
| Macro F1-score | 0.368 ± 0.108 |
| Video Accuracy | 0.479 ± 0.106 |

세 가지 Random Seed(0, 1, 2)의 결과를 평균 및 표준편차로 정리했습니다.

### Analysis

- MLP Baseline에서 학습 정확도는 높았지만 검증 성능이 낮아 과적합 문제가 확인되었습니다.
- Velocity Feature를 활용하여 동작의 시간적 변화를 반영하고자 했습니다.
- 추가 인물 데이터를 활용하여 데이터 다양성을 확보했습니다.
- LSTM을 적용하여 프레임 간 시간적 관계를 학습하도록 개선했습니다.
- 최종적으로 Flip Augmentation을 적용한 LSTM 모델을 실험했습니다.

Confusion Matrix와 세부 동작별 오분류 결과를 통해 클래스 간 혼동 양상을 분석했습니다.

## 7. Reproducibility

모든 실행 명령은 프로젝트 최상위 디렉터리에서 실행합니다.

### 1) Post-processing

```bash
python scripts/p1_2_post_processing.py --method none
```

### 2) Dataset Generation

```bash
python scripts/p2_create_dataset.py --method none
```

### 3) Model Training

실험별 설정과 모델 구조는 `scripts/models.py` 및 `scripts/common.py`에서 확인할 수 있습니다.

학습 스크립트는 `scripts/p3_train_mlp.py`입니다.

### 4) Prediction

```bash
python scripts/p4_predict.py --exp exp6_lstm_flip --seed 0
```

테스트 Keypoints를 활용하여 최종 모델의 예측 결과를 확인할 수 있습니다.

## 8. Limitations & Future Work

- 제한적인 학습 데이터로 인한 일반화 성능의 한계
- 공격과 방어 클래스 사이의 동작 유사성으로 인한 오분류
- 빠른 동작에서 발생하는 Keypoint 추적 오류
- 다양한 인물과 촬영 환경을 활용한 데이터 확장 필요

향후 데이터 증강, 인물별 정규화, 더 다양한 동작 데이터 확보 및 모델 구조 개선을 통해 분류 성능을 향상시키고자 합니다.
