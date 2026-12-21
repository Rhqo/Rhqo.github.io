# rhqo.github.io

Byungha Ko 의 홈페이지입니다. 빌드 과정이 없는 정적 사이트라서 파일을 그대로 올리면 됩니다.
공부 노트 블로그(Quartz)는 별도로 `/blog/` 에서 서비스됩니다.

## 내용 고치기

모든 내용은 `assets/js/data.js` 한 파일에 있습니다.

| 고칠 것 | 위치 |
| --- | --- |
| 이름·직함·소속·링크 | `SITE` |
| 소개 문단 | `ABOUT_HTML` |
| 연구 관심사 | `INTERESTS` |
| 소식 | `NEWS` |
| 논문 | `PUBS` |
| 경력·학력·수상·기술 | `EXPERIENCE`, `EDUCATION`, `AWARDS`, `SKILLS` |

- 값이 `null` 인 링크는 아이콘과 버튼이 나타나지 않고, 비어 있는 목록의 섹션은 숨겨집니다.
- 논문에 `thumb: "assets/img/….webp"` 를 주면 썸네일이, 없으면 `tag`(학회 약칭) 꼬리표가 표시됩니다.
- 일부 논문에만 `selected: true` 를 주면 `Selected | All` 탭이 생깁니다.
- CV 는 PDF 를 `assets/pdf/` 에 넣고 `SITE.cvLink` 에 경로를 적으면 버튼이 생깁니다.

## 미리 보기

```bash
python3 -m http.server 8000   # http://localhost:8000
```

## 그 밖에

- `404.html` 은 블로그가 `/` 에 있던 시절의 주소(`/Computer-Vision/…` 등)를 `/blog/…` 로 넘겨 줍니다.
- 밝은/어두운 테마 선택은 블로그와 같은 저장 키를 써서 두 사이트 사이에 이어집니다.
- 레이아웃은 [Minimal Light](https://github.com/yaoyao-liu/minimal-light) 계열을 따랐고, 아이콘은 Font Awesome Free (CC BY 4.0) 입니다.
