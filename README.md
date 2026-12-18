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
│   └── exp5_lstm_vel/
│       ├── config.json
│       ├── seed0.pth
│       ├── seed1.pth
│       └── seed2.pth
│
├── data/
│   ├── dataset/
│   │   ├── none/
│   │   └── sg_height/
│   │
│   ├── raw_keypoints/
│   │   ├── attack/
│   │   ├── defense/
│   │   └── evasion/
│   │
│   ├── test_keypoints/
│   │   ├── attack/
│   │   ├── defense/
│   │   └── evasion/
│   │
│   ├── demo_keypoints/
│   ├── demo_list.csv
│   └── sources.csv
│
├── results/
│   └── experiments.csv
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
├── requirements.txt
└── README.md
```

※ 실제 저장소에 포함된 파일을 기준으로 작성하며, 세부 데이터 파일은 생략하였습니다.

## 4. Dataset

### Data Collection

- Training / Validation: YouTube boxing tutorial videos
- Test: Training 및 Validation에 사용하지 않은 별도 인물의 영상
- Pose Estimation: MediaPipe BlazePose
- Keypoints: 33 body landmarks × 3 coordinates (x, y, z)

원본 동영상은 저작권 및 개인정보 문제로 GitHub에 업로드하지 않았으며, 추출된 Keypoints 데이터를 활용합니다.

### Dataset Configuration

| Parameter | Value |
|---|---|
| Sequence Length | 30 frames |
| Body Landmarks | 33 |
| Coordinates | x, y, z |
| Input Shape | (N, 30, 99) |
| Number of Classes | 3 |
| Data Split | Training / Validation / Test |

동일한 원본 영상에서 추출된 시퀀스가 학습 데이터와 테스트 데이터에 중복되지 않도록 원본 영상 단위로 분리했습니다.

## 5. Models & Experiments

초기 MLP 모델에서 시작하여 데이터 전처리, 특징 추출 및 모델 구조를 단계적으로 변경하며 성능을 비교했습니다.

| Experiment | Method |
|---|---|
| Exp 0 | MLP Baseline |
| Exp 1 | Longer Clips / SG Height |
| Exp 2 | Velocity Input |
| Exp 3 | Savitzky-Golay Filtering |
| Exp 4 | Additional Training Subjects |
| Exp 5 | LSTM with Velocity |
| Exp 6 | LSTM with Flip Augmentation |

### Final Model: EXP 5

최종 모델은 LSTM(Long Short-Term Memory) 기반의 시계열 분류 모델입니다.

관절 속도(Velocity) 데이터를 입력으로 활용하여 시간에 따른 동작 변화 패턴을 학습하도록 설계했습니다.

| Parameter | Value |
|---|---|
| Architecture | LSTM |
| Hidden Size | 64 |
| Optimizer | Adam |
| Learning Rate | 0.001 |
| Batch Size | 16 |
| Epochs | 30 |
| Sequence Length | 30 frames |
| Input Features | 99 |

Random Seed 0, 1, 2를 사용하여 모델을 학습하고 평가했습니다.

### Additional Experiment: EXP 6

EXP 6에서는 EXP 5의 LSTM 모델에 Horizontal Flip Augmentation을 적용하여 성능 변화를 확인했습니다.

그러나 EXP 5와 비교했을 때 전반적인 분류 성능이 개선되지 않아 EXP 5를 최종 모델로 선정했습니다.

## 6. Results & Evaluation

최종 모델인 EXP 5의 성능을 검증 데이터와 테스트 데이터에서 평가했습니다.

### Final Model Performance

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
- Horizontal Flip Augmentation을 추가로 적용하여 데이터 증강의 효과를 비교했습니다.

Confusion Matrix와 세부 동작별 오분류 결과를 통해 클래스 간 혼동 양상을 분석했습니다.

## 7. Reproducibility

모든 실행 명령은 프로젝트 최상위 디렉터리인 `Boxing-Action-Recognition/` 내부에서 실행합니다.

### 1) Post-processing

```bash
python scripts/p1_2_post_processing.py --method none
```

### 2) Dataset Generation

```bash
python scripts/p2_create_dataset.py --method none
```

### 3) Model Training

최종 모델인 EXP 5를 학습합니다.

```bash
python scripts/p3_train_mlp.py --exp exp5_lstm_vel --method none --model lstm --feature vel
```

Random Seed 0, 1, 2를 사용하여 학습 결과를 비교합니다.

### 4) Prediction

```bash
python scripts/p4_predict.py --exp exp5_lstm_vel --seed 0
```

테스트 Keypoints를 활용하여 최종 모델의 예측 결과를 확인할 수 있습니다.

※ 재현을 위해서는 각 단계에서 요구하는 Keypoints 및 데이터 파일이 준비되어 있어야 합니다. 원본 동영상은 저장소에 포함되어 있지 않으므로 새로운 영상에서 Keypoints를 추출하려면 별도의 영상 파일이 필요합니다.

## 8. Limitations & Future Work

- 제한적인 학습 데이터로 인한 일반화 성능의 한계
- 공격과 방어 클래스 사이의 동작 유사성으로 인한 오분류
- 빠른 동작에서 발생하는 Keypoint 추적 오류
- 다양한 인물과 촬영 환경을 활용한 데이터 확장 필요

향후 데이터 증강, 인물별 정규화, 더 다양한 동작 데이터 확보 및 모델 구조 개선을 통해 분류 성능을 향상시키고자 합니다.

---

**Final Model:** EXP 5 - LSTM with Velocity  
**Framework:** PyTorch
