# FL-AGPReID 구조 리팩터링 구현 계획

**목표:** 기존 실험의 수학과 관측 가능한 학습·평가 동작을 보존하면서 FL 실행 경로를 명시적 구성 요소와 공통 CLI로 통합한다.

**범위와 기준:** 사용자가 2026-12-24 대화에서 제공한 「FL-AGPReID 코드 구조 리팩터링」의 제약 및 검증 기준을 명세로 한다. VDT 모델·forward·loss·backbone은 수정하지 않는다. 기존 데이터/체크포인트/실행 프로세스를 보존하고 외부 라이브러리와 장시간 학습을 추가하지 않는다. unsupported 조합은 학습 시작 전 오류 처리한다. 성능 개선은 범위 밖이다.

## 조사 결과와 보존 기준

- 기준 작업트리는 `analysis/fedavg-identity`의 `3af2796`이며 원격보다 2커밋 앞서 있다. 미추적 실험과 실행 결과가 존재한다. 구현 승인 전 브랜치 전환, 파일 이동, 삭제, 커밋은 하지 않는다.
- `tools/train_fl.py` → `fastreid/federated/training.py::train`은 FastReID model/data/loss/optimizer를 사용하고, 카메라 또는 두 view client를 순차 실행한다. 매 client에서 `len(items)//batch * LOCAL_EPOCHS`번 업데이트하며 round·client별 optimizer를 새로 생성하고 step 단위 warmup/cosine LR을 쓴다. 공유 대상은 backbone, 나머지 client model state는 로컬에 보관한다.
- `training.py`의 objective 검증은 baseline 이외 objective를 camera로 제한하면서 dual prototype에는 view를 요구한다. 기존 view 실험은 `experiments/view_methods_20261220/view_trainer.py`가 소스 문자열을 치환해 제약과 STOP_ROUND 동작을 바꾸므로 단순히 validation을 삭제하거나 공통 루프로 옮기면 결과가 달라질 수 있다. 실험별 adapter 동작을 먼저 특성화한다.
- `experiments/agreidv2_resnet50_fedavg_20261223/train_fedavg.py`는 torchvision ResNet50+512 bottleneck, 무작위 batch, CE-only, SGD(momentum .9, decay .0005, Nesterov), backbone LR=0.1×base, bottleneck/head LR=base, sample-weighted FedAvg를 쓴다. 별도 head는 local이고 encoder 전체(backbone+bottleneck)를 집계한다. 이 스크립트는 `CLIENT_GROUPING`, `TRIPLET_WEIGHT` 등을 소비하지 않으므로 Triplet YAML을 넣어도 Triplet 실행이 보장되지 않는다.
- 형제 경로 `../MEDA/agreid_meda.py`는 동일 encoder 계열의 별도 loop, ID batch sampler와 batch-hard Triplet, covariance 기반 logits 및 aggregation을 구현한다. `WARMUP_ROUNDS=ROUNDS`이면 300회 내내 MEDA 보정 없이 CE(+선택적 Triplet)와 sample 가중 집계이지만 covariance 계산은 남는다. 구현의 실제 출처·권리 및 파일 hash, 사용 중 여부를 조사하고 확보한 코드에 근거해서만 이관한다. CARGO wrapper는 `load_splits`를 monkey patch한다.
- 기존 `aggregation.weighted_average`는 floating을 float32로 집계하고 non-floating buffer가 클라이언트 간 다르면 오류다. MEDA/별도 ResNet의 `weighted_state`는 floating 원래 dtype 연산, non-floating은 첫 클라이언트를 복사한다. 이 둘을 같은 정책으로 강제하지 않는다. BN running mean/variance와 `num_batches_tracked`, 클라이언트 순서를 확인한다.
- 기존 FastReID checkpoint는 `settings`, `round`, `global_backbone`, `clients`, `sizes`, `train_ids`, `val_ids`, `sam_previous_global`를 포함한다. MEDA는 `config`, `model`, `heads`, `covariance`, Python/NumPy/Torch/CUDA RNG 상태를 포함한다. 독립 ResNet checkpoint는 후자 계열이나 RNG 저장·resume을 제공하지 않는다. 이전 checkpoint의 정확한 resume 가능 범위를 과장하지 않는다.
- `tools/eval_camera_fl.py`, `tools/eval_camera_fl_fast.py`, `tools/eval_resnet50_fedavg.py` 및 `../MEDA/eval_agreid_meda.py`는 feature 추출과 일부 metric 경로가 중복된다. 본 데이터 프로토콜은 basename 중복과 동일 ID·동일 camera positive를 제외하며 동일 camera의 다른 ID는 유지한다. 최적화된 metric도 같은 유효 query·거리·순위 처리인지 별도로 대조한다.
- `experiments/`, `fastreid/federated/`, `tools/`에 `exec(compile(...))` 13곳을 확인했다. `early_consistency`, `partial_fedavg`, `layer_conflict`, oracle/global-local/cross-model perturbation, round branching과 view adapter 등이 대상이다. module 함수 교체와 날짜별 디렉터리 import도 있다. 일반 파일의 문자열 `replace`나 정상적인 project root 경로 추가를 동적 변조로 오분류하지 않는다.
- 기존 FastReID ResNet과 torchvision ResNet의 head·pooling·변환·키가 동일하다고 가정하지 않는다. 기존 checkpoint에서 strict load와 고정 입력 feature 동등성이 검증되기 전에는 model 변환·대체 금지.

## 작업 원칙과 격리

승인 후 우선 현재 worktree·미추적 파일·tmux pane의 실행 명령/프로세스와 출력 경로를 재확인한다. 현재 `3af2796`에서 별도 `refactor/fl-training` 브랜치와 별도 worktree를 만든다. 원본 worktree 및 `../MEDA`를 변경하지 않으며 미추적 파일을 임의로 복사·커밋하지 않는다. 별도 worktree에서 구형 코드와 refactor 결과를 비교한다. legacy 실행 파일은 동등성 통과 전 보존한다. 단계마다 해당 테스트가 실패에서 통과로 바뀌는 것을 확인하고 다음 단계로 이동한다. 커밋·푸시는 별도 사용자 지시가 있을 때만 수행한다.

## 단계별 계획

### 0. 실행 경로·기준선 고정

**대상:** `tools/train_fl.py`, `fastreid/federated/training.py`, `fastreid/federated/resnet50_fedavg.py`, `experiments/*/train*.py`, `../MEDA/agreid_meda.py`, 관련 YAML·평가 코드.

- [ ] 사용자에게 보이는 실험 목록별로 실제 실행 스크립트·YAML·source hash·model/head·split·sampler·loss·optimizer/LR·공유 키·BN·checkpoint를 기록한다. 실행 중 코드와 결과를 수정하지 않는다.
- [ ] 13개 동적 실행과 monkey patch 및 날짜별 import를 파일별로 분류하고 각 치환이 실행 순서와 수학에 미치는 영향을 기록한다. 실제 사용된 방법과 미실행 코드는 구별한다.
- [ ] 읽기 전용의 합성 fixture와 고정 RNG 기준 실험을 만든다. camera/view 각 client의 sample·identity·batch sequence·step count, 1–2 round의 loss/gradient/LR/state/BN 및 eval metric을 저장한다. 모든 출력은 별도 임시 디렉터리 사용.
- [ ] 기존 tests를 실행한다: `OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 /root/workplace/miniconda3/envs/fastreid/bin/python -m pytest -q tests/test_camera_federated.py tests/test_camera_objectives.py tests/test_fedsupwa.py tests/test_view_sam.py tests/test_partial_fedavg.py tests/test_resnet50_fedavg.py tests/test_early_consistency.py tests/test_dual_prototype.py`.
- [ ] 원본 경로별 차이·실행 가능한 golden 비교 범위·불가능한 항목을 문서화한다. 외부 MEDA 코드의 최신 상태와 라이선스가 확보되지 않으면 그 이관은 차단하고 관련 설정을 지원하지 않는다고 명시한다.

### 1. 설정 및 데이터 계약

**수정 후보:** `fastreid/federated/data.py`, `tools/train_fl.py`; 필요시 `fastreid/federated/config.py`, `tests/test_federated_config.py`.

- [ ] 유효 Dataset/Backbone/Client split/Aggregation/Objective/optimizer 조합과 legacy YAML mapping을 표로 고정한다. 기본값이 legacy별로 다른 경우 compatibility profile을 명시한다.
- [ ] 알 수 없는 키·값, 적용되지 않는 Triplet/SAM 설정, 불가능한 client 수, 불일치한 checkpoint 및 미지원 model 조합은 데이터·GPU 할당과 output 생성 전에 실패하는 테스트를 먼저 작성한다. 기존에 유효한 YAML은 프로파일로 의미를 보존한다.
- [ ] 기존 `load_data`, `camera_clients` 및 view grouping을 재사용하여 tuple/label/ordering/ID filtering을 비교한다. CE-only 샘플링과 ID sampler의 의미를 결합하지 않는다.
- [ ] 검증 성공 시 실제 활성 model/loss/weight/sampler/client/aggregation/LR를 기록하고 YAML의 소비 여부를 테스트한다.

### 2. 모델과 checkpoint 호환 경계

**수정 후보:** `fastreid/federated/resnet50_fedavg.py`, `fastreid/federated/training.py`, `tools/eval_resnet50_fedavg.py`; 필요시 `model.py`, `checkpoints.py`.

- [ ] FastReID model adapter와 기존 torchvision ResNet50+512 adapter의 feature input/output, preprocessing, 공유 encoder/local head 및 state key를 고정 입력과 기존 checkpoint로 비교한다. 별개의 architecture 식별자를 사용한다.
- [ ] 공유/개인화 state를 명시하는 인터페이스를 추가하되 legacy FastReID는 backbone만, ResNet 계열은 encoder 전체를 집계한다. int BN 버퍼 정책을 프로파일별로 유지한다.
- [ ] versioned 새 checkpoint와 양 legacy reader를 추가한다. old→new eval feature/metric과 round/start·RNG·optimizer/sampler 복원 범위를 검사하고 원본을 덮어쓰지 않는다. 저장되지 않은 RNG는 복원할 수 없다고 보고한다.

### 3. 공통 round와 client 루프

**수정 후보:** `fastreid/federated/training.py`, `tools/train_fl.py`; 필요시 `runner.py`, `client.py`; 테스트 `tests/test_federated_runner_parity.py`.

- [ ] 먼저 원본 FastReID 경로에서 1–2 round 샘플 순서, step 수, loss 구성, parameter group/LR, client/global states 및 checkpoint의 golden 테스트를 실행한다.
- [ ] round 진행과 local step을 명시적 함수로 추출하며 기본 설정의 순서·RNG·AMP·optimizer 생명주기·checkpoint 시점을 보존한다. public 진입점 `train(settings)`와 기존 CLI는 호환시킨다.
- [ ] 동일한 테스트를 torchvision ResNet CE-only 경로에 적용한 후 adapter를 연결한다. 각 경로의 다른 sampler, optimizer, 공유 범위와 BN 정책을 설정별로 그대로 유지한다.
- [ ] 손실 구성과 가중치, 실제 client 업데이트 횟수를 로그에 남기고 실험 설정과 대조한다.

### 4. aggregation과 objective 이관

**수정 후보:** `fastreid/federated/aggregation.py`, `partial_aggregation.py`, `fedsupwa.py`, `camera_objectives.py`, `view_sam.py`; 필요시 기능별 모듈.

- [ ] 샘플 가중 FedAvg, FedSupWA, Partial, Conflict 각각에 old/new 합성 state·비균등 client 크기·BN 정수 buffer·동일 norm·local block 보존 테스트를 만든다. 기존 `aggregation.py`를 패키지로 강제 변경하지 않는다.
- [ ] CE/Triplet, MOON, 기존 local prototype/dual prototype, FedRCL, L6 consistency 및 확인된 perturbation 수식을 순차 이관한다. loss 값과 gradient, teacher freeze·round timing·첫 round 처리 및 per-client identity bank를 비교한다. 임의의 논문 정식 구현으로 대체하지 않는다.
- [ ] FedSAM/FedLESAM 및 oracle의 direction, 2-pass 여부, BN buffer 복구, trajectory round 및 resume을 검증한다. oracle은 cross-view 데이터 접근이 필요한 실험임을 표시하고 불가능한 조합을 거부한다.
- [ ] 확보한 실제 MEDA 구현의 covariance 산출·round 전환·logit 보정·집계 가중치 및 optimizer 동작을 독립 objective/aggregation 조합으로 보존한다. 외부 구현 접근/재현이 불가능하면 임의 재구현 없이 미지원으로 둔다.

### 5. 평가와 legacy 실행 경로

**수정 후보:** `fastreid/federated/evaluation.py`, `tools/eval_camera_fl.py`, `tools/eval_camera_fl_fast.py`, `tools/eval_resnet50_fedavg.py`; 새 공통 CLI가 필요하면 `tools/eval_fl_unified.py`.

- [ ] 기존 FastReID와 torchvision 각 feature extractor 및 normalization/pooling을 유지한다. old checkpoints에서 같은 query/gallery ID·camera·feature와 distance를 비교한다.
- [ ] ALL/AA/GG/AG/GA 및 방향별 camera pair의 valid/invalid query, rank1/5/10, mAP/mINP를 원본과 비교한다. 동점·중복 basename·same-camera positive·empty positives를 명시적으로 테스트한다.
- [ ] 각 날짜별 wrapper를 공통 CLI의 명시적 설정 또는 함수 호출로 순차 전환한다. 13개 동적 실행 및 monkey patch 제거는 각 대응 실험의 parity가 통과한 후에만 한다. 기존 명령·YAML과 checkpoint 호환 범위를 문서화하고 재현하지 못하는 실험은 legacy로 보존한다.

### 6. 최종 검증 및 문서

- [ ] 위 전체 테스트와 `git diff --check`를 실행하고, 대상 실행 경로에서 동적 소스 치환·module monkey patch·날짜 간 training import가 남았는지 `rg`로 재검사한다. 정당한 잔여물이 있으면 파일·사유·범위를 보고한다.
- [ ] 3 datasets × camera/view와 허용 backbone/objective/aggregation 조합의 지원표, validation 오류, 각 checkpoint 형식·정확한 resume 가능 범위, 예제 YAML/명령을 README 또는 `docs/`에 작성한다.
- [ ] 1–2 round에 대해 sample/ID, loss, sampler, optimizer/LR, 공유/local params, aggregation/BN, save/load, 모든 검색 프로토콜의 old/new 비교 결과를 적는다. 수치 tolerance와 환경/seed 차이를 명시하며, 불일치 시 원인을 규명할 때까지 legacy를 삭제하지 않는다.
- [ ] 각 단계에서 변경 파일·통합 또는 남긴 중복·테스트 결과·기존 동작 차이·미해결 문제를 사용자에게 보고한다. 모든 범위를 구현했다고 주장하기 전에 전 단계 검증 결과를 다시 확인한다.

## 우선 검증해야 하는 실패 조건

1. 작은 client 또는 ID당 이미지 부족 시 sampler가 조용히 다른 batch를 만드는 경우: legacy별 batch sequence/오류 테스트.
2. BN 정수 buffer가 클라이언트마다 다른 경우: 양 집계 정책을 각각 확인하고 임의 변환 금지.
3. 동일 설정에서 실제 loss와 optimizer가 서로 다른 경로로 선택되는 경우: 미소비 키 fail-fast 및 활성 옵션 출력 테스트.
4. 오래된 checkpoint에 sampler/RNG 또는 personalized head가 없는 경우: 평가 가능 여부와 정확한 resume 불가능을 분리해 테스트.
5. empty positive·동점·동일 camera 다른 ID가 있는 평가: query별 원본/공통 metric 및 valid query 수 동등성 테스트.
