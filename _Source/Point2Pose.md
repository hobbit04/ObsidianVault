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
- 30Hz 의 속도로 실행됨(RTX 4090)
- **YCBMultiTrack** 데이터셋 공개
## Previous Limits
- MegaPose, [[FoundationPose]]: 한번 추적을 놓친 물체를 다시 추적하는 것이 불가능. 여러 물체를 동시에 추적하는 것이 불가능
- CosyPose, KMOPS: 시간적으로 연속적인 물체 자세 추정은 불가(여러 물체가 정지해 있는 scene에서는 추정 가능)
- BundleSDF: Neural field 방식이라 계산이 너무 오래걸림
- 6DOPE-GS: 물체가 화면 밖으로 나갔다가 들어오면 제대로 작동하지 않음(추적을 못한다는건가?)

## Method
