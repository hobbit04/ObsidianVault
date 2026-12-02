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

