# 반도체 결함 검사 데이터 분석

- **데이터** `반도체_결함_데이터_한글.csv` (63,909건 × 25열, 5나노 공정 3개)
- **질문** 광학 검사 장비가 기록한 값만으로 진짜 결함(REAL)과 가짜 결함(FALSE, Nuisance)을 구분할 수 있는가?

## 폴더 구조

```
project_qaqc/
├── data/
│   ├── raw/          # 원본 CSV (git에 올리지 않음, 각자 넣기)
│   └── processed/    # 전처리 결과 (git에 올리지 않음)
├── notebooks/        # 분석 노트북 (번호 순서대로)
│   └── 01_데이터개요.ipynb
├── src/              # 팀 공통 코드
│   ├── preprocess.py # 데이터 로딩·품질 flag·파생 변수
│   └── plot_setup.py # 한글 폰트·색상
└── reports/figures/  # 발표용 그림
```

## 시작하기

1. 저장소를 받는다: `git clone https://github.com/huiryeong/Project_QAQC.git`
2. 원본 데이터를 `data/raw/반도체_결함_데이터_한글.csv` 경로에 넣는다 (파일명 그대로).
3. 패키지 설치: `pip install -r requirements.txt`
4. 노트북 첫 셀에서 공통 모듈을 불러온다.

```python
import sys; from pathlib import Path
sys.path.append(str(Path.cwd().parent))
import src.plot_setup                      # 한글 폰트
from src.preprocess import load_processed  # 원본 + 품질 flag + 파생 변수
df = load_processed()
```

## 팀 규칙

| 규칙 | 이유 |
|---|---|
| `결함유형`은 불량여부 예측 입력에 쓰지 않는다 | 9번 = 전부 FALSE, 나머지 = 전부 REAL → 정답 누수 |
| 원본 값은 지우지 않고 `flag_범위이탈` 열로 표시한다 | 과제 PDF 범위와 다른 값의 원인이 확인되지 않음 |
| 공정별(PC·RMG·CBCMP)로 나눠서 비교한다 | 공정마다 REAL 비율(33·53·66%)과 신호 조건이 다름 |
| 모델 학습·평가는 `배치번호` 기준으로 나눈다 | 같은 로트가 섞이면 성능이 부풀려짐 |
| 그래프 아래에 "그래서 무엇을 알게 됐는가"를 한 줄씩 쓴다 | 발표·보고서에 바로 사용 |

## 노트북 계획

| 번호 | 내용 | 일정 |
|---|---|---|
| 01 | 데이터 개요 | DAY 2 (12/7) |
| 02 | 데이터 품질 점검·전처리 결정 | DAY 3 (12/8) |
| 03~05 | EDA: 단변량·이변량·그룹 비교·웨이퍼 맵·신호 품질 | DAY 4~6 (12/9~11) |
| 06~10 | 심화: 파생 변수·차원 축소·분류 모델·SHAP | DAY 7~9 (12/14~16) |

## 브랜치 규칙

- `main`은 확인된 결과만. 작업은 `이름/작업내용` 브랜치에서 (예: `heeryeong/02-quality`)
- 노트북은 **출력 포함해서** 커밋해 리뷰할 수 있게 한다.
- 같은 노트북을 두 명이 동시에 고치지 않는다 (노트북 충돌은 풀기 어려움).

## 미확인 사항

- 크기 컬럼 단위 (mm vs µm) — 튜터님 확인 필요
- 결함유형 번호별 의미
