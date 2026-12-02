---
School:
  - Tampere University
title: "OVE6D: Object Viewpoint Encoding for Depth-based 6D Object Pose Estimation"
venue: CVPR
date: 2022-04-07
tags:
---
[[OVE6D.pdf]]
## Task
CAD model을 갖고 있는 상태에서 마스크로 지정된 물체의 6D pose를 추정하는 것
Model based 방식
## Previous limit
물체마다 모델을 따로 학습하는 방식(PoseCNN, DenseFusion 등)이 먼저 제안되었다. 이후 Autoencoder 방식의 접근으로 처음 보는 물체에 대해서도 일반화가 되는 방법들이 제안되었지만, domain gap으로 인해 RGB에서 성능이 떨어졌다.
이 domain gap은 RGB 보다 depth 영역에서 적다는 것이 밝혀졌고 이에 따라 depth 기반의 방법들(CloudPose, StablePose 등)이 제안되었다. 
마지막으로 LatentFusion 등의 방법이 제안되었지만, 
1. 반복적으로 최적화가 필요해 느림
2. Occlusion에 취약
3. Pose가 라벨링된 참조 뷰 필요
라는 단점들이 있었다.
## Method
![[Pasted image 20261201142318.png|381]]
Codebooks에 있는 물체에 대해서만 결과를 내놓을 수 있다. 새로운 물체를 추가하려면 물체의 메시를 인코더를 거쳐서 codebook에 저장해야 한다(약 30초 소요). 이때 라벨은 inference 단계에서 codebooks을 참조하기 위해 필요하다. 

그래서, 
1. 물체의 종류(id)
2. 물체의 메시
3. 물체의 segmentation mask
가 주어져야 한다. 

구해야 하는 것은 $R$과 $t$ 인데, 이 논문의 특이한 점은 $R$을 두 개의 회전으로 나눴다는 것이다. $$R=R_\theta R_\gamma$$ 
- $R_\gamma$ : 카메라가 물체를 바라보고 있는 방향(시점, out-of-plane 회전)
- $R_\theta$ : 그 시점에서 물체가 평면 방향으로 얼마나 돌아가 있는가(이를 in-plane 회전 이라고 함)

**Codebook 구축**: 메시를 4000개 시점에서 렌더링하고, 각 depth 이미지를 인코더로 임베딩해 (임베딩, 회전) 쌍으로 저장한다. 인코더는 시점이 같으면 in-plane 회전이 달라도 같은 임베딩을 내도록 학습된다.

**추론**
1. 전처리: 마스크 영역 depth의 중앙값과 bbox 중심으로 초기 위치 $t_{init}$을 구하고, 128×128로 crop한다.
2. 시점 검색: 입력 임베딩과 cosine similarity가 높은 상위 K개 시점을 codebook에서 가져온다.
3. In-plane 회귀: 각 후보 시점의 렌더링 이미지와 입력을 비교해 2D 회전 $R_\theta$를 회귀하고, $R_\theta R_\gamma$로 3D 회전 후보를 만든다.
4. 검증: 각 후보의 일관성 점수를 매겨 상위 P개를 남긴다.
5. 위치 보정: 추정한 회전으로 렌더링한 뒤 다시 구한 중심 $t_{syn}$을 이용해 self-occlusion에 의한 오차를 보정한다($t_{est} = 2t_{init} - t_{syn}$).
6. 최종 선택: 렌더링 depth와 실제 depth의 차이가 큰 픽셀 비율이 가장 작은 후보를 고른다. 필요하면 ICP로 refine한다.

**학습**: ShapeNet 합성 데이터만 사용한다. 하나의 backbone에 세 head(시점 인코더, in-plane 회귀, 검증)를 붙여 end-to-end로 학습한다.

## Experiments
LINEMOD(LM), Occluded LINEMOD(LMO), T-LESS에서 평가했다. 모든 benchmark에서 학습 데이터는 사용하지 않고 ShapeNet으로만 학습한 모델을 그대로 썼다. 마스크는 합성 이미지로 학습한 Mask-RCNN으로 얻었다(GT 마스크 결과도 함께 보고). 설정은 N=4000, K=50, P=5이다.

| Dataset | Metric | OVE6D (MRCNN) | OVE6D (MRCNN + ICP) | 비교 |
|---|---|---|---|---|
| T-LESS | VSD | 69.4 | 74.8 | StablePose 73.0 (물체별로 실제 데이터 학습) |
| LM | ADD(-S) | 86.1 | 92.4 | LatentFusion 87.1 (GT 마스크 사용, OVE6D GT 마스크는 96.4) |
| LMO | ADD(-S) | 56.1 | 72.8 | PVNet 79.0 (물체별로 실제 데이터 학습) |

- T-LESS처럼 텍스처가 없고 대칭인 산업용 물체에서 특히 강하다. 대상 데이터로 학습하지 않고도 SOTA를 달성했다.
- LM/LMO에서는 실제 데이터로 학습한 RGBD 방법보다 낮지만, 합성 데이터만 쓴 방법 중에서는 가장 좋다. LatentFusion은 occlusion 때문에 LMO, T-LESS에서는 성능이 낮아 결과가 보고되지 않았다.
- GT 마스크를 쓰면 성능이 크게 오르므로, 마스크 품질이 성능을 좌우한다.

**모듈별 분석(LM)**
- 시점 검색: 약 70%가 오차 10° 이내로 검색된다. 합성 depth와 실제 depth의 차이가 작다(domain gap이 작음).
- In-plane 회귀: 오차 10° 기준 정밀도 73%, ICP를 쓰면 80%이다. GT 시점을 주면 90% 이상이다.
- 위치 보정: 오차 10mm 기준 정밀도가 13%(초기 위치)에서 60%로 오르고, ICP를 쓰면 81%이다.

**속도**: 물체당 약 50ms(RTX3090)이다. LatentFusion은 약 20초가 걸린다.

## Limitation
- 물체의 3D 메시가 필요하다.
- Instance segmentation 마스크가 필요하며, 마스크 품질에 따라 성능이 크게 달라진다.
