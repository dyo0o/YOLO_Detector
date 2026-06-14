# YOLO 기반 객체 탐지 시스템

실시간으로 영상에서 사람, 자동차, 휴대폰을 탐지하고 화면에 표시하는 프로그램입니다.

---

## 실행 환경

- Python 3.8 이상(패키지 버전에 따라 제한될 수 있으며, Python 3.11 권장)
- Windows

---

## 설치 방법

```bash
pip install -r requirements.txt
```

---

## 실행 방법

```bash
python main.py
```

---

## 설정값

`main.py` 상단의 설정값을 수정해 동작을 변경할 수 있습니다.

| 설정값 | 기본값 | 설명 |
|---|-----|---|
| `MODEL_PATH` | `yolo26n.pt` | 사용할 YOLO 모델 파일 경로 |
| `SOURCE` | `video/동영상 이름.mp4` | 입력 영상 경로 (웹캠 사용 시 `0`) |
| `LIMIT_VIDEO_FPS` | `True` | `True`로 설정하면 재생 FPS를 제한함 |
| `TARGET_VIDEO_FPS` | `15` | `LIMIT_VIDEO_FPS`가 `True`일 때 목표 FPS |
| `RESIZE_DISPLAY` | `True` | 화면 출력 크기 자동 축소 여부 |
| `DISPLAY_MAX_WIDTH` | `960` | 출력 화면 최대 너비 (px) |
| `DISPLAY_MAX_HEIGHT` | `540` | 출력 화면 최대 높이 (px) |

---

## 조작 방법

| 입력 | 동작 |
|---|---|
| `q` 또는 `ESC` | 프로그램 종료 |
| `→` (오른쪽 방향키) | Confidence 값 1 증가 |
| `←` (왼쪽 방향키) | Confidence 값 1 감소 |
| Confidence 트랙바 | 마우스로 탐지 민감도 조절 (1 ~ 100) |

---

## 탐지 클래스

| 클래스 | 박스 색상 |
|---|---|
| person (사람) | 초록색 |
| car (자동차) | 파란색 |
| cell phone (휴대폰) | 주황색 |
