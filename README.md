# Competitions

Kaggle 대회에 참가한 기록입니다. 대회마다 폴더를 하나씩 두고, 문제와 해결 방법, 결과를 정리합니다.

*Records of my Kaggle competitions. Each folder covers one competition: the problem, the approach and the result.*

## 1. HuBMAP + HPA: Hacking the Human Body

**[한국어로 보기](HuBMAP_HPA_HackingTheHumanBody/README.md)** | **[Read in English](HuBMAP_HPA_HackingTheHumanBody/README.en.md)**

### 한국어

- **문제:** 현미경으로 찍은 장기 사진에서 중요한 구조의 위치를 AI로 찾기
- **어려웠던 점:** 학습용 사진과 채점용 사진을 만든 기관이 달라 색, 크기, 조직 두께가 다름
- **해결 방법**
  - 학습용 사진을 채점용 사진과 비슷하게 바꿔 원본과 함께 학습
  - 사진을 넓게 보는 AI 모델(CoaT)을 선택
  - 장기마다 모델과 판단 기준을 따로 준비
- **결과:** 과학상(Scientific Prize, 상금 10,000달러), 1,174팀 중 35위로 은메달

### English

- **Problem:** Use AI to find key structures in microscope images of organs
- **Challenge:** The training and test images came from different organizations, so color, size and tissue thickness differed
- **Approach**
  - Altered the training images to resemble the test images and trained on both versions
  - Chose an AI model (CoaT) that takes in a wide view of the image
  - Prepared separate models and cut-offs for each organ
- **Result:** Scientific Prize ($10,000) and a silver medal, 35th of 1,174 teams

## 2. TensorFlow: Help Protect the Great Barrier Reef

**[한국어로 보기](TensorFlow_GreatBarrierReef/README.md)** | **[Read in English](TensorFlow_GreatBarrierReef/README.en.md)**

### 한국어

- **문제:** 바닷속 영상에서 산호를 먹는 불가사리를 AI로 찾기
- **어려웠던 점:** 넓은 바닷속 사진에서 작은 불가사리를 놓치지 않아야 함
- **해결 방법**
  - 물체를 찾는 공개 AI 모델(YOLOv5) 사용
  - 한정된 GPU에서 사진 크기와 모델 크기의 균형을 시험함. 제출 기록에서는 작은 모델에 큰 사진을 넣는 조합이 가장 좋았음
- **결과:** 4인 팀의 팀장으로 참가해 2,025팀 중 79위, 은메달

### English

- **Problem:** Use AI to find coral-eating starfish in underwater video
- **Challenge:** Small starfish had to be found in wide underwater scenes without missing any
- **Approach**
  - Used a publicly available object-finding AI model (YOLOv5)
  - Tested the balance between image size and model size on limited GPU memory; in the submission records, a small model with large images did best
- **Result:** Silver medal, 79th of 2,025 teams, as leader of a team of four
