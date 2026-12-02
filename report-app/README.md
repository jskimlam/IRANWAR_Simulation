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
