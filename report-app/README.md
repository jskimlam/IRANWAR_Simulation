# SM 계약 보고서

SM 오퍼 비교, China/NEA 가격 갭 분석, 2027 SM 수급 시뮬레이션을 원본 계산·장표 기능 그대로 통합한 서버 앱입니다.

- 접속 비밀번호, 앱 내 비밀번호 변경, 12시간 세션
- 보고서별 온라인 저장과 고정 링크
- R2 영속 저장, ETag 기반 동시 수정 충돌 방지
- 원본 HTML/PPT/PNG 내보내기 유지
- 원문은 gzip + AES-256-GCM 암호화 상태로만 소스에 포함
- 비밀번호 PBKDF2-SHA256, HttpOnly/Secure 세션 쿠키, Origin 검사

## 구성

`worker/server.js`: 서버와 인증, `worker/shell.html`: 통합 화면, `worker/bridge.js`: 기존 보고서 연결, `worker/seeds.json`: 암호화한 원본.

실행에는 R2 `BUCKET` 바인딩과 서버 비밀값 `CONTENT_KEY`, `SESSION_SECRET`, `INITIAL_AUTH`가 필요합니다. 비밀값을 공개 저장소나 클라이언트에 넣지 않습니다. 비밀번호와 저장 데이터는 저장소 커밋과 별개로 서버에 보관됩니다.

```sh
npm run build
npm run validate
node tests/server.test.mjs /absolute/path/to/original-html-directory
REPORT_FIXTURES=/absolute/path/to/original-html-directory npm run dev
```

개발 서버는 메모리 저장소와 별도의 테스트 인증을 사용합니다. `/__preview`는 개발 서버에만 있는 테스트 진입 경로이며 배포 Worker에는 포함되지 않습니다. 운영 데이터와 분리됩니다.

온라인 저장을 누르지 않은 수정은 기기 간 공유되지 않습니다. 충돌 시 현재 내용 HTML로 보관한 뒤 최신본을 다시 여세요. 사이트의 플랫폼 공개 범위는 앱 비밀번호와 별도입니다.

검증: 인증 거부, Origin 검사, 저장/복원, 충돌, 암호 변경 및 기존 세션 만료, 로그인 횟수 제한, 세 보고서 스크립트 구문 검사. 브라우저에서 세 보고서 열기/저장, 오퍼 수정 후 재접속 복원, PPT 내보내기 확인.

## 독립 서버 배포

GitHub 저장소의 `report-app`을 서비스 루트로 지정해 Dockerfile을 배포합니다.
서버는 같은 주소에서 로그인, 보고서 양식, 다운로드, 저장 API를 제공합니다.
`/data`에 쓰기 가능한 영구 볼륨을 연결하세요. SQLite에 보고서와 세션 서명 키를 보존합니다.
단일 인스턴스로 실행하고 서비스에 HTTPS를 적용합니다.

| 환경 변수 | 값 |
| --- | --- |
| PUBLIC_ORIGIN | 독립 서비스의 HTTPS 주소 |
| REPORT_PASSWORD | 최초 접속 비밀번호. 서버의 비밀 변수로 설정 |
| CONTENT_KEY | worker/seeds.json과 짝을 이루는 32바이트 Base64 키. 서버의 비밀 변수로 설정 |

기존 암호화 키를 사용할 수 없으면 세 보고서의 최신 HTML 백업을 비공개 작업 공간에서 원본으로 사용합니다.
오퍼 파일명에는 ‘오퍼’, 갭 분석 파일명에는 ‘CFR’을 포함하고, 수급 보고서를 세 번째 HTML로 둡니다.
`scripts/prepare-seeds.mjs`로 암호화 원본을 다시 생성하고 같은 실행에서 발급된 CONTENT_KEY를 사용합니다.
