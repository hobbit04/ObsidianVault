---
School:
  - ETH Zurich
venue: CVPR
date: 2025-05-07
---
[[One2Any.pdf]]
## Task
Model-free 세팅에서 6d pose estimation을 수행하는 것을 목표로 한다. 입력으로는 single RGB-D image만 받고 인코더-디코더 방식으로 pose를 추정한다.
## Previous Limits
크게 세 가지 환경으로 나눌 수 있다.
1. Model based
2. Multi view
3. Single view 
세 번째 카테고리에 속하는 기존 연구로는 **POPE**가 대표적이다. [[Oryon]]도 여기에 속하고 이 방식들은 보통 feature matching 을 이용한다. 하지만 single view라 occlusions이 일어나는 상황, texture가 없는 물체 등에서 약한 모습을 보인다. **NOPE**는 가능한 3d poses들에 대한 확률 분포를 계산하지만, 300개 가량의 후보들을 생성해야 해서 inference가 오래걸린다. 그리고 이산적으로 예측할 수밖에 없다는 한계도 존재한다. 
## Methods
Model free 이기 때문에 [[Oryon]]과 마찬가지로 Anchor(여기선 Reference)와 Query 이미지 두 개를 받아서 두 이미지 사이의 물체 위치 변환 $R, t$를 계산하게 된다.
$$Y_Q = g(Q,\ f_A(A;\theta_A);\ \theta_Q)$$
### ROC (Reference Object Coordinate)
NOCS와 비슷한 픽셀별 3D 좌표 맵이다. 다만 canonical frame 대신 **reference 카메라 frame**을 기준으로 삼아서 CAD 없이도 만들 수 있다.
- Reference: $Y_A = S\,K^{-1}A_D[A_M=1]$ (depth를 back-projection한 뒤 $S$로 정규화)
- Query GT: $Y_Q = S([R|t]P_Q)$ (GT pose로 reference frame에 옮긴 뒤 같은 $S$로 정규화)
### ROE → ROPE
Reference RGB, ROC map, mask를 concat해 conv 3층(residual)에 통과시킨 뒤 patch로 tokenize한다. 이 결과가 reference 물체의 latent 표현인 ROPE다. Feature matching을 하지 않아서 overlap이 작거나 occlusion이 있어도 강하다.
### OPD (Object Pose Decoding)
Stable Diffusion 구조를 가져왔다.
1. Pre-trained VQVAE(freeze)로 query RGB feature를 추출한다.
2. U-Net(fine-tune)의 cross-attention에서 query feature를 Q로, ROPE를 K, V로 사용한다.
3. Decoder(conv 5층 + upsampling)로 query ROC map $\hat Y_Q$를 예측한다.
- Loss: mask 영역에서의 Smooth L1 ($\beta=0.1$)
### Pose 계산
$\hat Y_Q$에 $S^{-1}$을 적용해 reference 카메라 좌표로 되돌린다. 그 결과와 query point cloud $P_Q$ 사이에서 **Umeyama**로 $[R|t]$를 구한다. 후보를 생성하거나 반복할 필요 없이 한 번에 계산된다.
### 학습 데이터
FoundationPose 합성 데이터(Objaverse + GSO, 4만 개 이상 물체, 이미지 200만 장 이상)와 OO3D-9D를 사용한다. 