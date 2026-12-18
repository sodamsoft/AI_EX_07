import os
import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, precision_score, recall_score, f1_score
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.preprocessing import MinMaxScaler, RobustScaler, MaxAbsScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.decomposition import PCA
current_dir = os.path.dirname(os.path.abspath(__file__))

# 데이터 로드 (현재 디렉토리 기준으로 파일 경로 지정)
#file_path = 'DryBeanDataset/Dry_Bean.csv'
file_path = os.path.join(current_dir, "DryBeanDataset/Dry_Bean.csv")

try:
    df = pd.read_csv(file_path)
except FileNotFoundError:
    print(f"오류: '{file_path}' 파일을 찾을 수 없습니다.")
    exit()

# 특성(X)과 타겟(y) 분리 (마지막 열이 'Class')
X = df.drop('Class', axis=1)
y = df['Class']

hy_C = 1.0
hy_kernel = 'rbf'
hy_gamma = 'auto' # [0.001, 0.01, 0.1, 1 , 'scale', 'auto'] : RBF, Poly, Sigmoid만 사용

bUsePreprocessing = True
bUsePCA = False

# --- 1. Train / Test Split (80:20) ---------------------------------------------------------------------------
'''
print("=== 1. Train / Test Split (80:20) ===")
# 학습 데이터와 테스트 데이터 분리
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


#if bUsePreprocessing:
#    X_train = X_train.rolling(window=3, center=True, min_periods=1).mean()
#print("X_train")
#print(X_train.head(10))
#print("X_train_sliding")
#print(X_train_sliding.head(10))


imputer = SimpleImputer(strategy='mean')
X_train = imputer.fit_transform(X_train)
X_test = imputer.transform(X_test)  # Data Leakage 방지를 위해 transform만 수행

# 전처리 Step 1: 데이터 스케일링
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# 모델 학습
svm_model_1 = SVC(kernel='rbf', C=hy_C, random_state=42)
svm_model_1.fit(X_train_scaled, y_train)

# 예측 및 평가
y_pred_1 = svm_model_1.predict(X_test_scaled)
print(f" 정확도 (Accuracy): {accuracy_score(y_test, y_pred_1):.4f}")
print(f" 정밀도 (Precision): {precision_score(y_test, y_pred_1, average='weighted'):.4f}")
print(f" 재현율 (Recall): {recall_score(y_test, y_pred_1, average='weighted'):.4f}")
print(f" F1-점수 (F1-score): {f1_score(y_test, y_pred_1, average='weighted'):.4f}\n")
'''

# --- 2. Train / Validation / Test Split (60:20:20) -------------------------------------------------------------------
print("=== 2. Train / Validation / Test Split (60:20:20) ===")
# 먼저 Train+Validation (80%)과 Test (20%)로 분리
X_train_val, X_test2, y_train_val, y_test2 = train_test_split(X, y, test_size=0.2, random_state=42)

# Train+Validation(80%)을 Train(60%)과 Validation(20%)으로 분리 (전체의 20%는 80% 중 25%에 해당)
X_train2, X_val, y_train2, y_val = train_test_split(X_train_val, y_train_val, test_size=0.25, random_state=42)





#------ 데이터 스케일링
scaler2 = StandardScaler()
#scaler2 = MinMaxScaler()
#scaler2 = RobustScaler()
#scaler2 = MaxAbsScaler()
X_train2_scaled = scaler2.fit_transform(X_train2)
X_val_scaled = scaler2.transform(X_val)
X_test2_scaled = scaler2.transform(X_test2)


#------- PCA 적용
# n_components=0.95 : 전체 분산의 95%를 유지하도록 주성분 개수 자동 결정

if bUsePCA:
    pca2 = PCA(n_components=0.999)

    X_train2_final = pca2.fit_transform(X_train2_scaled)
    X_val_final = pca2.transform(X_val_scaled)
    X_test2_final = pca2.transform(X_test2_scaled)

    print("[PCA 적용]")
    print(f"원본 특성 개수 : {X_train2.shape[1]}")
    print(f"PCA 특성 개수  : {X_train2_final.shape[1]}")
    print(f"설명된 분산 비율 : {pca2.explained_variance_ratio_.sum():.4f}")
    print()
else:
    X_train2_final  = X_train2_scaled
    X_val_final     = X_val_scaled
    X_test2_final   = X_test2_scaled

#------ 모델 학습
svm_model_2 = SVC(kernel=hy_kernel, C=hy_C, gamma=hy_gamma, random_state=42)
svm_model_2.fit(X_train2_final, y_train2)

# Validation 평가
y_val_pred = svm_model_2.predict(X_val_final)
print("[검증 데이터(Validation) 평가]")
print(f" 정확도 (Accuracy): {accuracy_score(y_val, y_val_pred):.4f}")
print(f" 정밀도 (Precision): {precision_score(y_val, y_val_pred, average='weighted'):.4f}")
print(f" 재현율 (Recall): {recall_score(y_val, y_val_pred, average='weighted'):.4f}")
print(f" F1-점수 (F1-score): {f1_score(y_val, y_val_pred, average='weighted'):.4f}\n")

# 최종 Test 평가
y_pred_2 = svm_model_2.predict(X_test2_final)
print("[테스트 데이터(Test) 최종 평가]")
print(f" 정확도 (Accuracy): {accuracy_score(y_test2, y_pred_2):.4f}")
print(f" 정밀도 (Precision): {precision_score(y_test2, y_pred_2, average='weighted'):.4f}")
print(f" 재현율 (Recall): {recall_score(y_test2, y_pred_2, average='weighted'):.4f}")
print(f" F1-점수 (F1-score): {f1_score(y_test2, y_pred_2, average='weighted'):.4f}\n")
