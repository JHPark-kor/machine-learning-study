# ML

## 01. Introduction

ML의 학습 원리를 익히고 분류·회귀·군집화 등 주요 모델을 바탕으로 데이터 분석에 활용한 실습 기록


## 02. Goals

### 1. ML 알고리즘 원리

- 퍼셉트론이 예측 오차에 따라 가중치를 갱신하는 과정 구현
- KNN과 선형 모델의 예측 방식 비교
- 규제 강도에 따른 Ridge, Lasso의 회귀계수 변화 확인

### 2. Model 설계, 검증

- 교차검증을 활용한 하이퍼파라미터 탐색
- **분류 임계값**에 따른 Precision, Recall, F1-score의 변화 비교
- Random Forest에서 주요 변수가 예측에 미치는 영향을 부분 의존도 그래프로 확인

### 3. 군집화, 차원 축소

- K-Means의 군집 수에 따른 **Inertia, Silhouette Score** 비교
- PCA로 차원을 축소하고 군집별 분포 시각화


## 03. Study Topics

### 교재 실습

| 주제 | 내용 | 실습 |
| --- | --- | --- |
| 01. **최근접 이웃** | KNN Classification, KNN Regression | [`1-1.ipynb`](%EB%8F%84%EC%84%9C/%ED%98%BC%EA%B3%B5%EB%A8%B8%EC%8B%A0%EB%9F%AC%EB%8B%9D/code/1-1.ipynb), [`3-1.ipynb`](%EB%8F%84%EC%84%9C/%ED%98%BC%EA%B3%B5%EB%A8%B8%EC%8B%A0%EB%9F%AC%EB%8B%9D/code/3-1.ipynb) |
| 02. **회귀** | Linear Regression, Ridge, Lasso | [`3-2.ipynb`](%EB%8F%84%EC%84%9C/%ED%98%BC%EA%B3%B5%EB%A8%B8%EC%8B%A0%EB%9F%AC%EB%8B%9D/code/3-2.ipynb), [`3-3.ipynb`](%EB%8F%84%EC%84%9C/%ED%98%BC%EA%B3%B5%EB%A8%B8%EC%8B%A0%EB%9F%AC%EB%8B%9D/code/3-3.ipynb) |
| 03. **분류** | Logistic Regression, Sigmoid, Softmax | [`4-1.ipynb`](%EB%8F%84%EC%84%9C/%ED%98%BC%EA%B3%B5%EB%A8%B8%EC%8B%A0%EB%9F%AC%EB%8B%9D/code/4-1.ipynb) |
| 04. **확률적 경사 하강법** | SGDClassifier | [`4-2.ipynb`](%EB%8F%84%EC%84%9C/%ED%98%BC%EA%B3%B5%EB%A8%B8%EC%8B%A0%EB%9F%AC%EB%8B%9D/code/4-2.ipynb) |
| 05. **결정 트리, Tuning** | Decision Tree, Cross-Validation, Grid Search | [`5-1.ipynb`](%EB%8F%84%EC%84%9C/%ED%98%BC%EA%B3%B5%EB%A8%B8%EC%8B%A0%EB%9F%AC%EB%8B%9D/code/5-1.ipynb), [`5-2.ipynb`](%EB%8F%84%EC%84%9C/%ED%98%BC%EA%B3%B5%EB%A8%B8%EC%8B%A0%EB%9F%AC%EB%8B%9D/code/5-2.ipynb) |
| 06. **앙상블** | Random Forest, Extra Trees, Gradient Boosting | [`5-3.ipynb`](%EB%8F%84%EC%84%9C/%ED%98%BC%EA%B3%B5%EB%A8%B8%EC%8B%A0%EB%9F%AC%EB%8B%9D/code/5-3.ipynb) |
| 07. **비지도학습** | K-Means, PCA | [`6-2.ipynb`](%EB%8F%84%EC%84%9C/%ED%98%BC%EA%B3%B5%EB%A8%B8%EC%8B%A0%EB%9F%AC%EB%8B%9D/code/6-2.ipynb), [`6-3.ipynb`](%EB%8F%84%EC%84%9C/%ED%98%BC%EA%B3%B5%EB%A8%B8%EC%8B%A0%EB%9F%AC%EB%8B%9D/code/6-3.ipynb) |
| 08. **퍼셉트론** | Prediction, Loss, Weight Update | [`02_perceptron.ipynb`](%EB%8F%84%EC%84%9C/%EC%8B%A4%EB%AC%B4%EB%A8%B8%EC%8B%A0%EB%9F%AC%EB%8B%9D/code/02_perceptron.ipynb) |
| 09. **신경망 기초** | Dense Layer, Softmax, Keras | [`7-1.ipynb`](%EB%8F%84%EC%84%9C/%ED%98%BC%EA%B3%B5%EB%A8%B8%EC%8B%A0%EB%9F%AC%EB%8B%9D/code/7-1.ipynb) |
| 10. **문서 분류** | TF-IDF, Logistic Regression, Pipeline | [`text_analyze_classfication.ipynb`](%EB%8F%84%EC%84%9C/%EB%A8%B8%EC%8B%A0%EB%9F%AC%EB%8B%9D%EC%99%84%EB%B2%BD%EA%B0%80%EC%9D%B4%EB%93%9C/code/text_analyze_classfication.ipynb) |

[혼공머신러닝](도서/혼공머신러닝/code/) · [실무머신러닝](도서/실무머신러닝/code/) · [머신러닝완벽가이드](도서/머신러닝완벽가이드/code/)

### 모델별 실습

| 주제 | 내용 | 실습 |
| --- | --- | --- |
| 11. **로지스틱 회귀** | Stratified K-Fold, ROC-AUC, Threshold | [`practice_LogisticRegression.ipynb`](%EC%8B%A4%EC%8A%B5/%EB%A1%9C%EC%A7%80%EC%8A%A4%ED%8B%B1%ED%9A%8C%EA%B7%80/practice_LogisticRegression.ipynb) |
| 12. **랜덤 포레스트** | Permutation Importance, Partial Dependence | [`practice_randomforest.ipynb`](%EC%8B%A4%EC%8A%B5/%EB%9E%9C%EB%8D%A4%ED%8F%AC%EB%A0%88%EC%8A%A4%ED%8A%B8/code/practice_randomforest.ipynb) |
| 13. **군집 수 선택** | Inertia, Silhouette Score, PCA | [`practice_kmeans.ipynb`](%EC%8B%A4%EC%8A%B5/KMeans/practice_kmeans.ipynb) |

[모델별 실습 모음](실습/)

별도로 준비한 실습 데이터와 모델 출력은 포함하지 않습니다.


## 04. References

### Books

- 박해선, [『혼자 공부하는 머신러닝+딥러닝』](https://www.hanbit.co.kr/books/B2002963743?code=B2002963743), 한빛미디어
- 권철민, [『파이썬 머신러닝 완벽 가이드』](https://wikibook.co.kr/pymlrev2/), 위키북스

### Documentation

- [scikit-learn Model Selection and Evaluation](https://scikit-learn.org/stable/model_selection.html) — 교차검증, 평가 지표
- [scikit-learn Permutation Feature Importance](https://scikit-learn.org/stable/modules/permutation_importance.html) — 변수 중요도 측정
