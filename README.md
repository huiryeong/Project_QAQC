# 반도체 결함 검사 데이터 분석 — 2팀 2진수

스파르타 QAQC 부트캠프 실전 프로젝트 (2026.12.04 ~ 12.21 발표)

- **팀장** 박희령 · **팀원** 석상필, 윤다빈, 심재용
- **데이터** `반도체_결함_데이터_한글.csv` (63,909건 × 25열, 공정 3개: PC → RMG → CBCMP)
- **질문** 광학 검사 장비가 기록한 값만으로 진짜 결함(REAL)과 가짜 결함(FALSE, Nuisance)을 구분할 수 있는가?

## 폴더 구조

```
Project_QAQC/
├── preprocess.py        # 팀 공통 전처리 (실행하면 data/data_preprocessed.csv 생성)
├── add_product.py       # 제품 A·B 열 추가 (PC·CBCMP는 픽셀, RMG는 스캔 간격)
├── model_eval.py        # 모델 평가 공통 함수 (로트 10묶음, 판정선 고르기, 성적표)
├── plot_setup.py        # 한글 폰트·색상 설정
├── requirements.txt
├── data/
│   ├── 반도체_결함_데이터_한글.csv   ← 원본 (저장소에 포함, clone하면 같이 받아짐)
│   └── data_preprocessed.csv        ← preprocess.py 실행 결과 (각자 생성, git 제외)
├── dashboard/           # 스트림릿 대시보드
│   ├── app.py               # 실행 파일 (아래 HTML을 창 전체에 띄움)
│   └── 결함_대시보드.html   # 화면과 데이터 전체 (1 품질 현황, 2 로트 진단)
├── notebooks/           # 분석 노트북 (번호 순서대로)
│   ├── 01_데이터개요.ipynb
│   └── 09_RMG_베이스라인.ipynb
└── reports/             # 성적표(csv)와 발표용 그림(figures/)
```

## 시작하기

1. 저장소 받기: `git clone https://github.com/huiryeong/Project_QAQC.git` (원본 데이터도 같이 받아짐)
   - 이미 받아둔 경우: `git pull`
2. 패키지 설치: `pip install -r requirements.txt`
3. 전처리 실행: `python preprocess.py` → `data/data_preprocessed.csv` 생성
4. 노트북에서 불러오기

```python
import sys; from pathlib import Path
sys.path.append(str(Path.cwd().parent))
import plot_setup                                   # 한글 폰트
import pandas as pd
from preprocess import model_features
df = pd.read_csv("../data/data_preprocessed.csv")
X, y = df[model_features(df)], df["is_real"]
```

## 대시보드 (Streamlit)

```bash
streamlit run dashboard/app.py
```

- 화면과 데이터는 모두 `dashboard/결함_대시보드.html` 안에 있다 (브라우저로 바로 열어도 같은 화면)
- CSV나 예측 파일을 바꿔도 화면 숫자는 자동으로 바뀌지 않는다. HTML 안의 데이터를 다시 넣어야 한다
- 실행 확인: `python tests/check_dashboard.py`

## 전처리 요약 (`preprocess.py`)

| 단계 | 내용 |
|---|---|
| 2. 변수 정리 | 중복 변수 제거(직경크기, 공정단계), 타깃 `is_real`(REAL=1), 키(`웨이퍼키`, `고유키`), 공정 원-핫(`공정_PC/RMG/CBCMP`) |
| 3. flag | `flag_측정이상`(면적·신호·에너지 0), `flag_명도포화`(4095), `flag_크기이상치`(공정별 log-IQR) |
| 4. 파생변수 | `SNR`, `채움률`, `종횡비`, `flag_면적불일치`, `좌표_x/y`, `각도_sin/cos`, `엣지`(>140mm) |
| 5. log 변환 | 크기 `log(x+1e-4)`, 신호 계열 `log1p`, 패치신호 `slog` (원본 열은 유지) |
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
| 판정선은 0.5가 아니라 유형별 REAL 손실 ≤ 2%를 지키는 선으로, 학습 묶음 안에서만 고른다 (`model_eval.py`) | 수율 우선 |
| 성적은 제품 A·B 따로, 지금 규칙과 나란히 낸다 | 검증은 제품군별 성적 (튜터 피드백) |
| 그래프 아래에 "그래서 무엇을 알게 됐는가"를 한 줄씩 쓴다 | 발표·보고서에 바로 사용 |

## 노트북 계획

| 번호 | 내용 | 일정 |
|---|---|---|
| 01 | 데이터 개요 | DAY 2 (12/7) ✅ 초안 |
| 02 | 데이터 품질 점검 (flag별 영향 비교) | DAY 3 (12/8) |
| 03~05 | EDA: 단변량·이변량·그룹 비교·웨이퍼 맵·신호 품질 | DAY 4~6 (12/9~11) |
| 06~10 | 심화: 차원 축소·분류 모델·SHAP | DAY 7~9 (12/14~16) |
| 09 | RMG 베이스라인 모델 (희령): 4개 모델 vs 지금 규칙 | 12/15 ✅ |

## 브랜치·커밋 규칙

- `main`은 리뷰가 끝난 결과만. 작업은 `이름/작업내용` 브랜치에서 (예: `davin/02-quality`)
- `main`에 합칠 때는 Pull Request를 열고 1명 이상 확인 후 merge
- 노트북은 **출력 포함해서** 커밋한다
- 같은 노트북을 두 명이 동시에 고치지 않는다 (노트북 충돌은 풀기 어려움)
- 공통 코드(`preprocess.py`)를 바꾸면 스크럼에서 공유

## 미확인·팀 결정 필요

- [ ] 크기 컬럼 단위 (mm vs µm) — 강사님 확인
- [ ] 결함유형 번호별 의미 — 강사님 확인
- [ ] 엣지 기준 135mm vs 140mm — 팀 결정 (`preprocess.py`의 `EDGE_THRESHOLD`)
