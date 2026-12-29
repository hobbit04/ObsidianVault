---
School:
  - MIT
venue: ECCV
Lab:
  - Boston Dynamics
date: 2026-08-25
---
[[Point2Pose.pdf]]
## Tasks
- 여러 rigid 물체의 6d pose 추정
- 물체가 움직이고, 가려지고, 서로 상호작용 하는 경우에도 시간축에 대해 연속적인 추정을 하는 것이 목표
- Model-free
- 고정된 Single RGB-D 카메라로 촬영한 비디오
- **YCBMultiTrack** 데이터셋 공개
## Previous Limits
- MegaPose, [[FoundationPose]]: 한번 추적을 놓친 물체를 다시 추적하는 것이 불가능. 여러 물체를 동시에 추적하는 것이 불가능
- CosyPose, KMOPS: 시간적으로 연속적인 물체 자세 추정은 불가(여러 물체가 정지해 있는 scene에서는 추정 가능)
- BundleSDF: Neural field 방식이라 계산이 너무 오래걸림
- 6DOPE-GS: 물체가 화면 밖으로 나갔다가 들어오면 제대로 작동하지 않음(추적을 못한다는건가?)

## Method
![[Pasted image 20261228163711.png]]
핵심은 query point와 keypoint의 구분이다. 
- Query point: 물체의 위치를 추적하는데 사용될 수 있는 특징이 있는 2차원 점. 현재 시점에 보이든, 보이지 않든 사라지지 않고 유지된다. 몇 번 프레임의 어느 지점인지를 순서쌍 $(t_q, u_q)$로 저장한다. 
- Keypoint: Query point 집합에서 선택된 점들로, 3차원 상에 있는 점들이고 물체를 sparse 하게 나타내는 point cloud가 된다. 위 그림에서 Keypoint Map으로 나타난 그림의 각 점들이 keypoint이다. 이는 비디오의 프레임에 의존하지 않고 물체마다 하나씩 존재한다.
### 2D (Point) Tracker
Query point 들이 존재한다고 하자. 각 query point가 현재 프레임의 어느 좌표에 해당되는지, 그 대응을 찾는 것이 2d point tracker 가 하는 일이다(그림에선 2D Tracker 로 표기). 입력으로 query point, 즉 $(t_q, u_q)$의 집합을 받고 각 원소마다 $(u_t, \delta_t, \sigma_t)$를 내놓는다. 

>여기서 일어나는 일은, 3차원 시공간에서의 어텐션과 비슷하다. 3차원 상에 query point 들을 쭉 늘어놓고, 각 query끼리 유사도를 계산한 다음(이 과정은 생략되지만) 가장 유사한 query를 각 프레임에서 고르는 것이다. 특정 시점에 보이지 않더라도 그 정보를 $\delta$에 저장하고 유지하는 방법을 통해 사라졌다 나온 물체에 대한 추적을 가능하게 했다

### Sampling 
특정 조건을 만족하는 경우, 새로운 keypoints 를 얻을 필요가 생긴다. 이를 얻기 위해 먼저 SuperPoint 라는 방법을 이용해 후보 keypoints 집합을 얻는다. 이후 greedy 하게 아래 수식을 최대화 하는 점을 선택한다. $$J_k=\lambda s_k+(1-\lambda)\min(\frac{d_k}{r_\text{ideal}},1)-\beta \rho(d_k)$$
첫 번째 항은 물체의 trackability, 두 번째 항은 spatial spread 정도를 높게 가져가도록 유도하고 마지막 항은 기존에 있던 keypoint 들과 너무 가깝지 않도록 penalize 한다.

### Frame-to-map
이제 모델의 최종 output이 될 $T^C_{O_{i, t}}$ 를 구해야 한다. 물체마다 구한 keypoint map과 현재 프레임에서 만든 point cloud가 최대한 일치하게 하는 변환(Translation)을 의미한다. 

Query point 중에서 안보이는 점들과 Keypoint map에 없는 점들은 무시한다. 남은 점들과 현재 프레임의 depth 정보를 이용해 3d point cloud를 만든다. 이를 $\tilde{p}_n$ 라고 한다. Map에는 이미 검증된 keypoint 들이 저장되어 있는데, 그 중 $\tilde{p}_n$를 만드는데 사용된 점들만으로 구성된 $p_n$을 만들고 두 point cloud를 이용해 T를 구한다.

**Outlier 처리**
$\tilde{p}_n, p_n$에는 근본적으로 outlier가 많기 때문에, 직접적으로 [[SVD]]를 사용해 해를 구하는 방법은 큰 오차로 이어질 수 있다. [[RANSAC]]을 사용하면 되는 것 아닌가 싶을 수 있지만 여기선 naive하게 [[RANSAC]]을 사용하면 문제가 있다. 

논문의 머그컵 예시를 보면, 대부분의 점들은 회전 대칭인 컵 부분에 있고 소수의 점들만 손잡이에 위치한다. 회전을 얼마나 했는지 판단하려면 손잡이 부분을 봐야하는데, RANSAC은 근본적으로 더 많은 inlier가 나타나는 회전을 고르기 때문에 회전을 하지 않았다고 보게 된다. 

여기선 RANSAC을 여러번 함으로써 문제를 해결한다. 이를 Multi-hypothesis 방법이라고 한다.
1. RANSAC + SVD -> inlier 가장 많은 $T$ 계산
2. $T$의 inlier를 대응 목록에서 제거
3. 남은 점들에 다시 RANSAC, 제거.
4. $H$번 반복해서 후보 $\mathcal{H}=\{T_1, T_2, ..., T_H\}$ 생성.  
5. 각 후보 $T$에 대해 dense depth 를 만들고 정답 TSDF와의 오차 계산. 
6. 오차가 가장 작은 후보를 최종적으로 선택

즉 후보 pose들을 만들고, 각 후보들을 이용해 메시 복원을 한 다음 메시가 가장 잘 일치하는 후보를 고르는 방식으로 outlier를 처리했다.

(그래프 최적화 부분은 잘 모르겠어서 남겨둠. TSDF로 메시 복원하는 부분은 trivial 해보임.)

## Experiments

