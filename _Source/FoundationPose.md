---
Lab:
  - NVIDIA
title: "FoundationPose: Unified 6D Pose Estimation and Tracking of Novel Objects"
date: 2024-03-26
---
[[FoundationPose.pdf]]

## Task
Model based와 Model free 모두의 상황에 대해서 6D pose 추정을 하는 방법을 제시한다. 또한 처음 보는 물체에 대해 트래킹도 가능하다. 
## Previous Limits
## Method
### 데이터 생성
LLM을 활용해서 데이터 셋을 만들어낸다. 필요해지면 읽어봐도 될 듯..?
### Neural Object Modeling
Model free 세팅에서 사용하기 위한 부분으로, field 기반의 표현법으로 물체를 나타낸다. [[_Source/NeRF|NeRF]]와 비교하자면 신경망으로 3D 객체를 표현하는 아이디어는 동일하고 density 기반이 아니라 [[Signed Distance Function|SDF]]로 객체를 나타내는 방법을 사용한다.
기본적으로 render-and-compare 방법이기 때문에, 2d로 렌더링을 할 방법이 필요하다. 그래서 neural field 방식을 채택한 것으로 보인다.
![[Pasted image 20261202212846.png|312]]
두 개의 네트워크 $\Omega, \Phi$ 가 있다. 
- $\Omega$ : Geometry Function. 3차원 점을 입력받아 Signed distance value $s$를 내놓는다. 
- $\Phi$ : Appearance Function. $s$를 만드는 과정에서 생성되는 형상 feature, point normal $n$, view direction $d$를 입력으로 받아 색상 $c$를 내놓든다. 
Object surface는 $\Omega(x)=0$인 $x$들의 집합이 된다. 
### Pose Hypothesis Generation
많은 pose 후보를 뿌리고 → 각각 신경망으로 다듬는 단계
1. **Initialization**
	- Translation: 검출 box 내 depth 중앙값의 3D 점
	- Rotation: icosphere 시점 42개 × in-plane 회전 12개 = **504개 후보**
2. **Refinement** (render-and-compare)
	- 현재 pose로 렌더링한 이미지 1장 vs 관측 crop → $\Delta t, \Delta R$ 예측
	- **Pose-conditioned cropping**: 검출 box가 아닌 현재 pose 기준으로 crop → crop 내 위치·크기 어긋남이 translation 오차의 신호가 됨
	- **Disentangled update**: $t^+ = t + \Delta t$, $R^+ = \Delta R \otimes R$ (카메라 좌표계). 회전이 위치에 영향을 주지 않아 학습이 쉬움
	- Loss: $\Delta t, \Delta R$에 대한 L2
	- 반복: estimation 5회, tracking 1회
- 학습 시 회전 노이즈 최대 20° → 정답 근처에서 시작한 후보만 수렴 → 아래 Pose Selection 단계가 필요

### Pose Selection
다듬어진 후보들의 점수를 매겨 최고를 선택
- **Hierarchical comparison**
	1. 각 후보: 렌더링 vs crop 비교 → embedding $F \in \mathbb{R}^{512}$
	2. 모든 후보의 $F$끼리 self-attention (position encoding 없음) → 점수 $\mathbf{S} \in \mathbb{R}^K$
	- 절대 점수 대신 후보 간 상대 비교로 판단
- **Pose-conditioned triplet loss** (contrastive learning formulation)
	- $\mathcal{L}(i^+, i^-) = \max(\mathbf{S}(i^-) - \mathbf{S}(i^+) + \alpha, 0)$
	- Positive/negative는 GT 기준 ADD로 결정. Positive가 GT와 회전 거리 $d$ 이내인 pair만 사용
	- 표준 triplet과 달리 후보마다 crop이 달라 anchor를 공유하지 않음
	- Contrastive learning은 "상대 비교로 학습"하는 큰 틀이고, 여기서는 표현 학습이 아닌 ranking 학습에 적용한 것
