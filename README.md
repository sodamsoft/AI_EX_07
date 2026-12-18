# AI_EX_07
서포트 벡터 머신(SVM) 기반 다중 클래스 모델 검증

# overview
데이터 준비부터 최적 모델 검증까지 5단계 머신 러닝 워크플로우
<img width="1499" height="351" alt="image" src="https://github.com/user-attachments/assets/6de7ff08-1d8a-445a-936d-8189bdfeeddf" />

☞ 실험 검증 체계 : 모델 성능과 데이터 전처리 무결성 동시 확보
    모든 단계에서 학습 세트(Train) 기준으로만 적합(fit)을 수행하여 검증 및 테스트 단계로의 데이터 누수를 원천 차단했음. 

# 데이터 셋
Kaggle Dry Bean 공개 데이터를 확보하여 16개 형태 특성 기반의 다중 품종 분류 과제. 

<img width="1725" height="316" alt="image" src="https://github.com/user-attachments/assets/eb21a07e-0944-466f-b27a-5bad76a86607" />

# 데이터 분할
<img width="1705" height="307" alt="image" src="https://github.com/user-attachments/assets/7bd1ca6e-de6c-421d-a754-8e71a71d6df8" />


# 하이퍼 파라메터 및 튜닝

모델 선정  : SVM

Kernel 에 따른 성능 지표
<img width="748" height="450" alt="image" src="https://github.com/user-attachments/assets/44c4eac8-8404-4d74-bf29-b1c707572e56" />

C에 따른 성능 지표
<img width="742" height="445" alt="image" src="https://github.com/user-attachments/assets/db5e144a-49cb-4ab1-b5bf-433e526c5868" />

gamma에 따른 성능 지표
<img width="752" height="452" alt="image" src="https://github.com/user-attachments/assets/97cd3460-ef03-401d-9721-1144173da462" />

스케일링 기법 비교
<img width="759" height="468" alt="image" src="https://github.com/user-attachments/assets/fc5050a8-49c5-4f71-86fe-c1be9ffb2a17" />

# 최종 분류 성능 및 지표 평가
최종 정확도 : 93.4%
최종 정밀도 : 0.9344
최종 재현율 : 0.9341

# 결론
 거리 기반 분류기인 SVM 특성에 맞춘 적절한 전처리(StandardScaler)와 정규화 규제 하이퍼파라미터 튜닝(kernel=RBF, C = 1.0, gamma=‘scale’)을 통해 정확도 약 93.39% 및 F1-Score .9341을 안정적으로 확보함.



