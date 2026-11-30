---
venue: CVPR
date: 2024-07-25
School:
  - University of Trento
  - Queen Mary University of London 
Lab:
  - FondazioneBruno Kessler
title: Open-vocabulary object 6D pose estimation
---
[[Oryon.pdf]] 
## Task
한 씬에 대한 서로 다른 두 이미지를 받아서 텍스트 프롬프트가 지정한 물체를 특정하고, 상대 위치를 계산한 결과를 내놓는 것을 목표로 한다. 
Estimating relative 6d pose.

## Previous Limits
**1. Model-free pose estimation of novel objects** (Gen6D, OnePose, OnePose++)
- 접근: CAD 모델 없이 새로운 물체를 다루며, 대신 여러 장의 reference view나 **RGB 비디오 시퀀스**를 쓴다. 이 시퀀스에 [[Structure from Motion|SfM]]([[COLMAP]])을 돌려 프레임마다 카메라 포즈를 복원한다.
- 한계: 테스트할 때마다 비디오를 찍고 전처리를 해야 하며, Gen6D는 복원한 point cloud를 사람이 직접 crop하고 정렬해야 할 만큼 절차가 복잡하다. OnePose++는 텍스처가 적은 물체까지 다루지만 테스트 요구사항은 OnePose와 같다. 무엇보다 물체가 물리적으로 곁에 없으면 비디오를 찍을 수 없으므로 이런 방법을 쓸 수 없다. 또한 대부분 별도의 detector나 segmenter로 물체를 먼저 crop하는 단계가 필요하다.

**2. Relative pose estimation**
- 접근: reference view(anchor)를 기준으로 query 이미지 속 물체의 상대 포즈를 추정한다.
	- NOPE: 상대 회전을 조건으로 하는 autoencoder를 학습한다. 테스트 때는 여러 방향의 reference feature를 만들고, query와 가장 비슷한 것의 방향을 고른다. 새로운 물체에서 평가했고 물체 모델도 쓰지 않는다.
	- LatentFusion: NOPE와 설정이 비슷하지만 RGB 대신 RGBD를 써서 translation까지 추정한다.
- 한계: NOPE는 **회전만** 예측하고 실제 환경에서는 검증하지 않았다. 대부분의 방법은 RGB만 다루며 translation을 추정하지 못한다. 또한 anchor와 query가 **서로 다른 씬**인 경우는 고려하지 않는다.

**3. 6D pose tracking** (BundleTrack, BundleSDF)
- 접근: 연속된 두 프레임 사이의 상대 포즈를 추정하고, 이전 프레임들의 표현을 memory pool에 저장해 활용한다.
- 한계: 연속 프레임과 누적된 이전 정보에 의존하므로, reference가 **단일 시점 이미지 한 장**뿐인 상황에는 적용할 수 없다.

**4. Point cloud registration** (ObjectMatch 등)
- 접근: feature 추출 + matching + registration 파이프라인을 쓰거나 end-to-end로 최적화한다. ObjectMatch는 씬 안의 물체를 검출해 object match를 암묵적으로 계산함으로써, overlap이 적은 두 씬 조각도 정합한다.
- 한계: Oryon의 설정에서는 두 씬이 **대상 물체 부분만** 겹친다. overlap이 극도로 작아 기존 방법보다 훨씬 어렵다. 또한 어느 부분을 정합해야 하는지 지정할 수단(텍스트 등)도 없다.

**5. 언어를 활용한 기존 연구**
- 한계: 관련 task에서 언어를 쓴 사례는 있지만, 대상 물체의 **localization**에만 썼다. 텍스트의 semantic 정보로 feature matching까지 guide하지는 않았다.

> [!summary] 정리
> 기존 방법은 (i) 비디오 시퀀스 같은 **물체의 사전 정보**가 필요하거나, (ii) 회전만 추정하거나, (iii) 같은 씬이나 연속 프레임을 가정한다. Oryon은 **텍스트 프롬프트만으로** 물체를 지정하고, **서로 다른 두 씬의 RGBD 이미지 한 쌍**만으로 full 6D 상대 포즈를 추정하도록 문제를 새로 정의한다.

## Method
학습은 크게 네 단계로 이뤄진다
### Encoding
두 이미지를 그대로 CLIP 이미지 인코더에 통과시켜서(크롭 없이) 두 개의 Feature maps $E^A, E^Q$를 얻는다. 앞으로 $A$는 Anchor, $Q$는 Query를 의미한다. 텍스트 프롬프트도 CLIP의 텍스트 인코더에 통과시켜 text feature $e^T$를 얻는다. 
CLIP 인코더의 특징: 의미(semantic)에 대한 정보는 풍부. 하지만 외형(appearance), 공간 등의 정보는 부족함
이 Task의 목적은 단순히 이미지를 설명하는게 아니라, 동일한 물체로 보이는 특징점들을 대응시키는 것이다. $\rightarrow$ 공간에 대한 정보가 추가로 필요함!
### Text-visual fusion
그 추가 정보를 Swin Transformer를 이용해서 만들어준다. 두 이미지를 그대로 해당 신경망에 통과시켜 $\phi_{TV}$라는 신경망의 입력으로 준다. 이 신경망은 첫 번째 단계에서 인코딩 된 결과와 이 guidance 결과를 입력으로 받아 [[Cost Volume]]을 만들어낸다. 여기까지의 과정이 아래 figure에 나타난다.
![[Pasted image 20261130002925.png|312]]
여기서 계산되는 Cost는 이미지 인코더의 결과 $E^A, E^Q$와 $e^T$ 사이의 비용이며, 두 이미지 사이의 비용이 아니다. 그리고 guidance 인코더의 결과는 cost aggregation 단계에 사용된다. 
### Decoding
인코더가 차원을 다 줄여놨으니(24 x 24) 디코더를 사용해 최종적으로 Feature maps $F^A, F^Q$를 생성한다. 이때 guidance encoder의 결과를 input feature map에 붙여서(concat) 디코더를 통과시킴으로써 공간에 대한 정보를 추가한다. 
![[Pasted image 20261130221212.png|397]]
마지막으로 segmentation head를 붙여서 프롬프트로 지정된 물체의 마스크를 생성한다. 

### Optimization
손실함수는 최종적으로 다음과 같이 정의된다. $$l=\lambda_Ml_M+l_F$$여기서 $l_M$과 $l_F$는 각각 Dice loss, Feature loss를 의미한다. 
- Dice loss: Segmentation을 학습 시키기 위한 mask loss로, cross entropy보다 효과가 좋았다고 한다. 예측과 정답이 얼마나 겹치는지를 최적화한다. 
- Feature loss: Matching을 학습시키기 위한 FCGF 계열의 loss 이다. Positive loss와 Negative loss의 가중합으로 구성되며 각각 같은 부위를 가리키면 가까워지게, 다른 부위를 가리키면 멀어지게 만드는 방식이다. 

---

### Test(Matching & Registration)
1. 마스크 추정
2. Feature map에서 마스크에 해당하는 feature만 선택
3. A -> Q 방향으로 nearest neighbor 방식으로 feature를 선택한다. 최대 500쌍을 넘지 않도록 한다.
4. 3D 좌표로 변환시키고, 해당 point cloud 에서 상대 Pose를 추정한다. 여기선 PointDSC 라는 알고리즘을 이용한다.
