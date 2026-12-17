# FedAvg identity feature analysis

## 범위와 방법

- CARGO 공식 test의 query 312장, gallery 50,712장을 사용했다. Query와 gallery의 중복 파일명을 제거하면 이미지 51,024장, 2,500 ID이다. 모든 분석은 기존 test 결과를 관찰하는 **탐색적 분석**이다.
- Aerial Independent, Ground Independent는 각각의 단일 모델로 모든 Aerial/Ground 이미지를 처리한다. FedAvg는 global backbone 하나를 사용한다. 이는 Aerial 데이터와 Ground 데이터를 각기 다른 모델로 처리했던 기존 Independent 결과와 다르다.
- VDT feature는 기존 평가와 같은 L2-normalized `(global token − view token)`이다. Pretrained ViT는 ImageNet pretrained ViT-Base의 L2-normalized CLS feature이므로 구조와 feature 정의 차이를 포함하는 기준선이다. Ensemble은 독립 모델의 L2-normalized feature를 이어 붙여 다시 정규화한 1,536차원 feature다.
- 공식 평가의 동일 파일과 같은 카메라의 정답 제외 규칙을 적용했다. AA/GG/AG/GA의 유효 query는 각각 40/112/94/66개다.
- 이 실험에는 별도 held-out validation ID가 없다. View probe의 학습/평가는 공식 test ID를 1,750/750으로 나눈 것이므로 probe 내부에서 ID는 분리되어 있으나, 독립적인 validation 실험은 아니다. 모든 결과는 seed 42 한 번이다.

## 4방향 ReID 및 ensemble

단위는 mAP (%). 각 행은 하나의 모델 또는 ensemble로 query와 gallery의 두 view를 모두 처리한다.

| 모델 | AA | GG | AG | GA | Same-view | Cross-view |
|---|---:|---:|---:|---:|---:|---:|
| Pretrained ViT CLS | 0.69 | 0.02 | 0.03 | 0.03 | 0.36 | 0.03 |
| Aerial Independent | 11.24 | 2.69 | 1.17 | 2.24 | 6.97 | 1.70 |
| Ground Independent | 20.90 | 65.55 | 22.45 | 26.25 | 43.23 | 24.35 |
| FedAvg Global | 41.90 | 57.74 | 28.18 | 28.91 | 49.82 | 28.54 |
| Aerial + Ground feature ensemble | 21.92 | 63.70 | 22.23 | 26.57 | 42.81 | 24.40 |

별도로 실행한 기존 공식 평가기와 이 분석의 재검색 mAP는 최대 약 0.000004%p 차이였다. Ensemble은 학습 방식과 feature 차원이 다르므로 FedAvg와의 차이를 aggregation의 인과 효과로 해석할 수 없다.

## Positive/negative similarity

네 유형에서 각각 100,000개 이미지 쌍을 복원추출하고 모든 모델에 같은 쌍을 사용했다. 쌍의 평균은 이미지 쌍 가중치이며, 같은 view의 positive에는 같은 카메라 쌍도 포함된다. 이는 retrieval의 query/gallery 제외 규칙과 다르다.

| 모델 | Same positive | Same negative | Cross positive | Cross negative | Cross mean gap |
|---|---:|---:|---:|---:|---:|
| Pretrained ViT CLS | 0.35829 | 0.31713 | 0.22744 | 0.21862 | 0.00882 |
| Aerial Independent | 0.99430 | 0.99200 | 0.99296 | 0.99151 | 0.00145 |
| Ground Independent | 0.90306 | 0.77094 | 0.85416 | 0.77301 | 0.08115 |
| FedAvg Global | 0.96705 | 0.91990 | 0.95520 | 0.92055 | 0.03466 |
| Ensemble | 0.94868 | 0.88147 | 0.92356 | 0.88226 | 0.04130 |

Aerial 모델은 positive와 negative 모두 1에 가까워 평균적인 구분 폭이 작다. 반면 Ground 모델은 FedAvg보다 평균 cross-view gap이 크지만 cross-view mAP는 낮다. 따라서 평균 similarity gap만으로 retrieval 순위를 판단할 수 없다. 모델 간 cosine 분포의 위치와 스케일도 함께 살펴야 한다.

분포: [확대 PNG](../logs/analysis_fedavg_identity_vit_20261216/similarity_distributions_zoom.png) · [PDF](../logs/analysis_fedavg_identity_vit_20261216/similarity_distributions_zoom.pdf) · [전체 범위 PNG](../logs/analysis_fedavg_identity_vit_20261216/similarity_distributions.png). 확대 그림의 X축은 0.5–1.0이고 밀도는 전체 −1–1 범위에서 계산했다. Pretrained ViT의 값은 대부분 확대 구간 밖에 있어 확대 그림에서는 제외했으며 전체 범위 그림에 포함했다.

## Query별 nearest-positive / nearest-negative margin

각 query의 margin은 가장 유사한 유효 positive의 cosine에서 가장 유사한 유효 negative의 cosine을 뺀 값이다. 동일 파일과 같은 카메라의 정답을 제외하며, positive 또는 negative가 없는 query는 제외한다. 아래 margin은 AA/GG 및 AG/GA의 **방향별 평균을 동일 가중**으로 평균했고, 실패율은 AG·GA 유효 query 160개를 합쳐 계산했다.

| 모델 | Same margin | Cross margin | Cross margin ≤ 0 |
|---|---:|---:|---:|
| Aerial Independent | -0.00224 | -0.00227 | 99.38% |
| Ground Independent | -0.00823 | -0.02313 | 71.88% |
| FedAvg Global | 0.00113 | -0.00427 | 70.00% |
| Ensemble | -0.00425 | -0.01176 | 71.25% |

Cosine scale이 다른 모델의 raw margin 크기만으로 우열을 단정하기 어렵다. 실패율은 정상적인 tie가 없을 때 rank-1 실패율과 대응하며 mAP와 같은 지표는 아니다.

## View bias와 representation similarity

표준화와 balanced logistic regression은 probe의 train ID에서만 fit했으며 test ID 750개로 평가했다. 다음은 balanced accuracy다.

| 모델 | View probe balanced accuracy | 같은 ID의 view별 중심 거리 |
|---|---:|---:|
| Pretrained ViT CLS | 99.78% | 0.6186 |
| Aerial Independent | 99.68% | 0.0670 |
| Ground Independent | 99.73% | 0.3147 |
| FedAvg Global | 99.83% | 0.1723 |
| Ensemble | 99.85% | 0.2276 |

중심 거리는 두 view 모두 있는 2,424개 ID를 동일 가중 평균했다. 모든 표현에서 view가 거의 분류 가능하지만, 이 결과만으로 view 정보가 ReID에 해로운지 판단할 수는 없다. 모델마다 feature 분포와 scale이 다르므로 거리의 절대값도 신중히 비교한다.

중심화된 linear CKA는 같은 이미지 5,000장을 seed 42로 표본추출해 계산했다. FedAvg–Aerial은 **0.4933**, FedAvg–Ground는 **0.8693**, Aerial–Ground는 **0.4104**다. 이는 이 표본의 Ground 표현 구조와 FedAvg 표현 구조가 더 유사하다는 관찰이지, 어떤 클라이언트가 결과를 유발했다는 증거는 아니다. FedAvg와 Ground의 top-10 검색 결과 평균 중복률은 유효한 방향별 query 312개에서 **46.22%**, FedAvg와 Aerial은 **8.65%**였다.

## 공분산 스펙트럼

동일 ID same-view / cross-view feature 차이 각각 20,000쌍으로 중심화된 공분산을 계산했다. Inter-ID 공분산은 이미지 평균이 아니라 ID별 중심을 동일 가중했다. Pair 조건과 가중치가 서로 달라 세 covariance의 trace를 직접적인 분산 분해로 해석해서는 안 된다.

| 모델 | Cross intra-ID trace | Cross intra-ID effective rank | 상위 10개 고유값 비율 |
|---|---:|---:|---:|
| Aerial Independent | 0.01296 | 156.5 | 29.22% |
| Ground Independent | 0.28069 | 163.6 | 26.92% |
| FedAvg Global | 0.08546 | 200.4 | 23.33% |
| Ensemble | 0.14682 | 185.6 | 26.07% |

[스펙트럼 PNG](../logs/analysis_fedavg_identity_vit_20261216/covariance_spectra.png) · [PDF](../logs/analysis_fedavg_identity_vit_20261216/covariance_spectra.pdf). 독립 모델들의 좌표계가 서로 다르기 때문에 별도의 정렬 없이 고유벡터 간 subspace 방향 차이를 결론 내리지 않았다.

## 라운드 내 local과 aggregation

아래는 같은 **재학습 실행**에서 1·5·10·15·20라운드의 checkpoint를 사용했다. `사전 global`은 해당 라운드 시작 전 모델, `Aerial/Ground local`은 그 모델에서 각 클라이언트가 한 라운드 학습한 뒤 집계 전 모델, `사후 global`은 그 둘을 집계한 모델이다. 각 local 모델 하나로 양쪽 view를 평가했다. 값은 cross-view mAP (%)이다.

| Round | 사전 global | Aerial local | Ground local | 사후 global |
|---:|---:|---:|---:|---:|
| 1 | — | 0.06 | 6.22 | 0.73 |
| 5 | 15.19 | 14.19 | 15.08 | 17.44 |
| 10 | 23.77 | 21.75 | 23.99 | 25.36 |
| 15 | 27.31 | 24.68 | 27.63 | 27.45 |
| 20 | 28.97 | 28.85 | 28.21 | 28.54 |

5라운드에서 양 local은 사전 global보다 낮고 aggregation 후에는 높아졌다. 그러나 15라운드에서는 Ground local이 사후 global보다 높았고, 20라운드에서는 사후 global도 사전 global보다 낮았다. 따라서 aggregation이 매 라운드 cross-view 성능을 회복한다거나 local training이 항상 성능을 훼손한다고 일반화할 수 없다. 1라운드 사전 초기 모델의 평가는 저장돼 있지 않다.

## 아직 확인하지 못한 것

- Centralized VDT 학습 checkpoint가 없어 FedAvg와 centralized의 성능·feature gap은 계산하지 못했다. 같은 데이터와 평가 규칙으로 만든 checkpoint가 필요하다.
- Layer-wise feature/gradient 및 local 단계별 feature similarity·view probe는 아직 계산하지 않았다. 현재 covariance와 CKA는 최종 output feature 기준이다.
- 공식 test 결과와 한 seed를 사용했으므로 통계적 유의성, 새로운 test ID에 대한 일반화, 세 원인(knowledge deficiency/forgetting/integration failure)의 인과 관계는 입증되지 않았다.

## 결과 및 실행 코드

- 전체 feature 및 수치: `logs/analysis_fedavg_identity_full_20261216/`, `logs/analysis_fedavg_identity_vit_20261216/`
- 라운드별 local 평가: `logs/analysis_fedavg_identity_20261216/round_*_aerial.json`, `round_*_ground.json`
- 코드: `tools/extract_fixed_view_features.py`, `prepare_identity_manifest.py`, `extend_identity_features.py`, `extract_pretrained_vit_features.py`, `analyze_identity_features.py`, `analyze_identity_retrieval.py`, `analyze_identity_covariance.py`, `plot_identity_distributions.py`, `plot_identity_covariance.py`
- 통계 설정: `configs/Federated/cargo_identity_vit_analysis_seed42.yml`. 결과 디렉터리는 기존 파일 덮어쓰기를 막으므로 재실행 시 설정의 `OUTPUT`을 변경한다.
