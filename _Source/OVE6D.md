---
School:
  - Tampere University
title: "OVE6D: Object Viewpoint Encoding for Depth-based 6D Object Pose Estimation"
venue: CVPR
date: 2022-04-07
---
[[OVE6D.pdf]]
## Task
CAD model을 갖고 있는 상태에서 마스크로 지정된 물체의 6D pose를 추정하는 것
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