# 반도체 결함 검사 데이터 분석 — 2팀 2진수

스파르타 QAQC 부트캠프 실전 프로젝트 (2026.12.04 ~ 12.21 발표)

- **팀장** 박희령 · **팀원** 석상필, 윤다빈, 심재용
- **데이터** `반도체_결함_데이터_한글.csv` (63,909건 × 25열, 공정 3개: PC → RMG → CBCMP)
- **질문** 광학 검사 장비가 기록한 값만으로 진짜 결함(REAL)과 가짜 결함(FALSE, Nuisance)을 구분할 수 있는가?

## 폴더 구조

```
Project_QAQC/
├── preprocess.py          # 팀 공통 전처리 최종본 + EDA용 load_eda() (실행하면 data/data_preprocessed_v2.csv)
├── preprocess_모델링.py   # 모델링·대시보드 예측에 쓴 전처리 (실행하면 data/data_preprocessed.csv)
├── add_product.py         # 제품 A·B 열 추가 (PC·CBCMP는 픽셀, RMG는 스캔 간격)
├── model_eval.py          # 모델 평가 공통 함수 (로트 묶음, 판정선 고르기, 성적표)
├── eda_scale.py           # EDA 그래프를 원래 단위 눈금으로 보여주는 도우미
├── eda_utils.py           # 원래 단위 EDA 공용 함수 (RMG 제품별 EDA)
├── band_pitch_maps.py     # RMG 스캔 띠 간격으로 제품 A·B 구분
├── plot_setup.py          # 한글 폰트·색상 설정
├── requirements.txt
├── data/
│   ├── 반도체_결함_데이터_한글.csv   ← 원본
│   ├── cbcmp_split.csv              ← CBCMP 학습·시험 로트 구분
│   ├── predictions/                 ← 공정별 예측 결과 (pred_PC·RMG·CBCMP.csv)
│   ├── data_preprocessed.csv        ← preprocess_모델링.py 결과 54열 (노트북들이 읽는 파일, git 제외)
│   └── data_preprocessed_v2.csv     ← preprocess.py 결과 68열 (git 제외)
├── notebooks/             # 분석 노트북: 공정_번호_내용 (아래 표)
├── scripts/
│   ├── pc/pc_modeling.py            # PC 모델링 (유형별 손실 1.5%)
│   ├── rmg/                         # RMG 학습(로트 8:2)·그리드서치
│   ├── make_pred_rmg.py             # RMG 예측 CSV 만들기
│   └── make_pred_cbcmp.py           # CBCMP 예측 CSV 만들기
├── reports/               # 성적표(csv)와 발표용 그림(figures/)
├── dashboard/             # 스트림릿 대시보드 (app.py + 결함_대시보드.html)
└── tests/check_dashboard.py
```

## 노트북

파일 이름은 `공정_번호_내용`이다. 번호는 처음 만든 번호를 그대로 두었다 (그림 파일 이름 `reports/figures/번호_...png`와 맞춤). 번호가 없는 것은 보충 EDA다.

| 공정 | 노트북 | 내용 |
|---|---|---|
| 공통 | `공통_01_데이터개요` | 데이터 구조·타깃·공정 구성 |
| 공통 | `공통_02_전처리_근거` | 전처리 각 단계의 근거 |
| 공통 | `공통_03_웨이퍼위치_배치효과` | 웨이퍼 맵·반경·각도·슬롯·로트 효과 |
| 공통 | `공통_06_결함유형_공정비교` | 공정별 결함유형 비교 |
| 공통 | `공통_EDA_원본변수` | 원본 변수 요약 통계 |
| 공통 | `공통_EDA_전처리데이터` | 전처리 데이터 구조·타깃 분포 |
| PC | `PC_05_EDA` | PC 공정 EDA |
| PC | `PC_EDA_패치신호` | 패치신호 심층 분석 |
| RMG | `RMG_02_제품별_EDA` | 띠 간격으로 제품 A·B를 나눠 본 EDA |
| RMG | `RMG_06_EDA` | RMG 공정 EDA |
| RMG | `RMG_08_결함유형별_특성` | 결함유형별 특성 (10번 vs 9번) |
| RMG | `RMG_09_베이스라인` | RMG 모델 4종 vs 지금 규칙 |
| RMG | `RMG_EDA_기준편차` | 기준편차 구분력 |
| CBCMP | `CBCMP_04_공정분석` | CBCMP 공정 분석 |
| CBCMP | `CBCMP_07_제품별_분석` | 제품 A·B 비교 |
| CBCMP | `CBCMP_08_결함유형_제품비교` | 제품별 결함유형 (99번 등) |
| CBCMP | `CBCMP_09_모델링_데이터준비` | 모델링 데이터 준비 |
| CBCMP | `CBCMP_10_모델링_방법비교` | 규칙·모델 비교 |
| CBCMP | `CBCMP_11_모델해석_SHAP` | 최종 모델 SHAP 해석 |
| CBCMP | `CBCMP_EDA_위치_검출면적` | 엣지·내부별 검출면적 |

## 시작하기

1. 저장소 받기: `git clone https://github.com/huiryeong/Project_QAQC.git` (원본 데이터도 같이 받아짐)
   - 이미 받아둔 경우: `git pull`
2. 패키지 설치: `pip install -r requirements.txt`
3. 전처리 실행: `python preprocess_모델링.py` → `data/data_preprocessed.csv` 생성 (노트북들이 읽는 파일)
4. 노트북은 `notebooks/` 폴더에서 실행한다 (노트북 안의 경로가 `../data/` 기준)
5. 노트북에서 불러오기

```python
import sys; from pathlib import Path
sys.path.append(str(Path.cwd().parent))
import plot_setup                                   # 한글 폰트
import pandas as pd
from preprocess import model_features
df = pd.read_csv("../data/data_preprocessed.csv")
X, y = df[model_features(df)], df["is_real"]
```

**EDA는 원래 단위로** 본다 (log 변환은 모델링용).

```python
from preprocess import load_eda, eda_features
from eda_scale import tv, orig_axis   # 쏠린 변수: 눈금 간격만 로그, 숫자는 원래 값
df = load_eda()                       # 원래 단위만 (log_·pz_ 없음)
```

## 대시보드 (Streamlit)

```bash
streamlit run dashboard/app.py
```

- 화면과 데이터는 모두 `dashboard/결함_대시보드.html` 안에 있다 (브라우저로 바로 열어도 같은 화면)
- CSV나 예측 파일을 바꿔도 화면 숫자는 자동으로 바뀌지 않는다. HTML 안의 데이터를 다시 넣어야 한다
- 실행 확인: `python tests/check_dashboard.py`

## 전처리 파일이 두 개인 이유

| 파일 | 쓰는 곳 | 차이 |
|---|---|---|
| `preprocess.py` | EDA 노트북(`load_eda`), `scripts/pc/pc_modeling.py` | 12-10 보완 포함: flag 5종 추가, 기준편차 0 → 빈 값, SNR log 방식, 공정 내 표준화(`pz_`), EDA용 함수 |
| `preprocess_모델링.py` | `공통_02·03`, `RMG_09`, `CBCMP_07·09·10·11`, `scripts/make_pred_*.py`, `data_preprocessed.csv`를 읽는 노트북 | 12-07 기준 |

모델링과 대시보드 예측은 12-07 기준으로 만들어졌다. 12-10 보완 버전으로 바꾸면 모델 입력 변수가 늘고 기준편차에 빈 값이 생겨 결과 숫자가 달라지므로, 발표 숫자를 재현할 수 있도록 두 파일을 그대로 둔다.

## 전처리 요약 (`preprocess.py`)

| 단계 | 내용 |
|---|---|
| 2. 변수 정리 | 중복 변수 제거(직경크기, 공정단계), 타깃 `is_real`(REAL=1), 키(`웨이퍼키`, `고유키`), 공정 원-핫(`공정_PC/RMG/CBCMP`) |
| 3. flag | `flag_측정이상`(면적·신호·에너지 0), `flag_명도포화`(4095), `flag_크기이상치`(공정별 log-IQR) |
| 4. 파생변수 | `SNR`, `채움률`, `종횡비`, `flag_면적불일치`, `좌표_x/y`, `각도_sin/cos`, `엣지`(>140mm) |
| 5. log 변환 | 크기 `log(x+1e-4)`, 신호 계열 `log1p`, 패치신호 `slog` (원본 열은 유지) |
| 5-2. 공정 내 표준화 (선택) | `pz_` 열. `model_features(df, use_pz=True)`일 때만 입력에 포함 |
| EDA용 | `load_eda()`: 1~4단계만 (원래 단위), `eda_features(df)`: EDA에서 볼 숫자 변수 |
| 6. 모델 입력 | `model_features(df)` → 31개 (키·타깃·결함유형·문자열·log 원본 제외) |

## 팀 규칙

| 규칙 | 이유 |
|---|---|
| `결함유형`은 불량여부 예측 입력에 쓰지 않는다 | 9번 = 전부 FALSE, 나머지 = 전부 REAL → 정답 누수 |
| 원본 값은 지우지 않고 flag 열로 표시한다 | 이상치 원인이 확인되지 않음 |
| 원본 CSV는 수정하지 않는다 | 모두 같은 원본에서 시작. 바꿀 내용은 `preprocess.py`에서 처리 |
| 저장소는 private으로 유지한다 | 부트캠프 제공 데이터 포함 |
| 공정별(PC·RMG·CBCMP)로 나눠서 비교한다 | 공정마다 REAL 비율(33·53·66%)과 신호 조건이 다름 |
| 모델 학습·평가는 `배치번호` 기준으로 나눈다 | 같은 로트가 섞이면 성능이 부풀려짐 |
| 모델은 공정별로 만들고, 제품 열(`add_product.py`의 `제품_B`)을 입력에 넣는다 | 검사 조건·제품이 결과를 가름 (튜터 피드백) |
| 그리드서치 점수는 정확도가 아니라 `roc_auc`, `cv=GroupKFold`, `groups=배치번호` | 목표는 '진짜를 지키며 가짜 거르기'라 정확도와 맞지 않음 |
| 판정선은 0.5가 아니라 유형별 REAL 손실 ≤ 1.5%를 지키는 선으로, 학습 묶음 안에서만 고른다 | 수율 우선. 최종 기준 1.5% (`model_eval.py` 기본값 0.02는 초기 베이스라인 기준) |
| 성적은 제품 A·B 따로, 지금 규칙과 나란히 낸다 | 검증은 제품군별 성적 (튜터 피드백) |
| 그래프 아래에 "그래서 무엇을 알게 됐는가"를 한 줄씩 쓴다 | 발표·보고서에 바로 사용 |

## 브랜치·커밋 규칙

- `main`은 리뷰가 끝난 결과만. 작업은 `이름_작업내용` 브랜치에서 (예: `박희령_모델링`)
- 2026.12.21 모든 작업 브랜치를 `main`에 합침 (`제출_정리`)
- `main`에 합칠 때는 Pull Request를 열고 1명 이상 확인 후 merge
- 노트북은 **출력 포함해서** 커밋한다
- 같은 노트북을 두 명이 동시에 고치지 않는다 (노트북 충돌은 풀기 어려움)
- 공통 코드(`preprocess.py`)를 바꾸면 스크럼에서 공유

## 미확인·팀 결정 필요

- [ ] 크기 컬럼 단위 (mm vs µm) — 강사님 확인
- [ ] 결함유형 번호별 의미 — 강사님 확인
- [ ] 엣지 기준 135mm vs 140mm — 팀 결정 (`preprocess.py`의 `EDGE_THRESHOLD`)
