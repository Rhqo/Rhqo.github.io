/* ==========================================================================
   data.js — 홈페이지의 모든 내용은 이 파일에서만 고칩니다.
   (index.html / style.css / main.js 는 건드릴 필요가 없습니다)

   SITE        이름·소속·링크 등 기본 정보 (null 인 링크는 아이콘/버튼이 숨겨짐)
   ABOUT_HTML  About 문단 (HTML 허용)
   INTERESTS   연구 관심사 목록 (HTML 허용)
   NEWS        소식. date 는 YYYY-MM-DD, 비어 있으면 섹션이 숨겨짐
   PUBS        논문. selected:true 가 일부에만 있으면 Selected | All 탭이 생김
   EXPERIENCE / EDUCATION / AWARDS / SKILLS
               비어 있는 섹션은 자동으로 숨겨집니다.

   초안 출처: CV(2025-04 판), 블로그 About, arXiv. "확인 필요" 표시를 검토하세요.
   ========================================================================== */

const SITE = {
  name: "Byungha Ko",
  // 확인 필요: CV(2025-04) 기준 직함·소속입니다. 현재와 다르면 고치세요.
  position: "Research Intern",
  affiliation: "KIST",
  affiliationLink: "https://www.kist.re.kr",
  // 수집 봇을 피하려고 메일 주소를 둘로 나눠 둡니다 (main.js 에서 합침)
  emailUser: "rhqo123",
  emailDomain: "gmail.com",
  github: "https://github.com/Rhqo",
  scholar: null,   // 예: "https://scholar.google.com/citations?user=..."
  linkedin: null,
  twitter: null,
  blog: "/blog/",
  cvLink: null,    // 예: "assets/pdf/CV_Byungha_Ko.pdf" (파일을 넣으면 버튼이 생김)
  portrait: "assets/img/profile.webp",
  updated: "2026-12-21",
};

const ABOUT_HTML = `
<p>I am a research intern at the Computer Vision and Image Processing Lab of the
<a href="https://www.kist.re.kr" target="_blank" rel="noopener">Korea Institute of Science and Technology (KIST)</a>,
where I work on vision-language models for situation awareness and open-world object detection.
I received my B.S. in Computer Engineering from
<a href="https://www.hongik.ac.kr" target="_blank" rel="noopener">Hongik University</a> in 2025.</p>
<p>I want to understand recent research and the algorithms behind it in depth, especially
vision-language models (VLMs) and visual foundation models (VFMs). I keep my study notes on my
<a href="/blog/">blog</a> — a personal knowledge repository, so the notes there may not always be accurate.</p>
`;

const INTERESTS = [
  "Computer Vision",
  "Multimodal Learning — vision-language models (VLMs) and visual foundation models (VFMs)",
  "Robot Vision",
  "Machine Learning",
];

/* 최신순으로 정렬되어 5개까지 보이고, 더 있으면 "Show all" 버튼이 생깁니다. html 은 HTML 허용. */
const NEWS = [
  {
    date: "2026-10-05",
    html: 'New preprint on arXiv: <a href="https://arxiv.org/abs/2610.05911" target="_blank" rel="noopener">Every View Counts</a>, on evaluating multi-view panoptic segmentation.',
  },
  {
    date: "2025-02-01",
    html: "Received my B.S. in Computer Engineering from Hongik University.",
  },
];

/* 논문
   tag    : 왼쪽 꼬리표(학회 약칭). thumb 가 있으면 썸네일 위에 겹쳐 표시
   date   : 정렬용 (YYYY-MM-DD, 대략이어도 됨)
   links  : [{label, url}] 순서대로 버튼. 첫 링크가 제목 링크가 됨
   abstract / bibtex / note / thumb / selected 는 선택 사항 */
const PUBS = [
  {
    id: "lee2026every",
    tag: "arXiv",
    date: "2026-10-05",
    title: "Every View Counts: View-Consistent Panoptic Quality for Multi-view Panoptic Segmentation",
    authors: "Youngmin Lee, Byungha Ko, Guhnoo Yun, Dong Hwan Kim",
    venue: "arXiv preprint",
    links: [{ label: "arXiv", url: "https://arxiv.org/abs/2610.05911" }],
    bibtex:
      "@article{lee2026every,\n" +
      "  title   = {Every View Counts: View-Consistent Panoptic Quality for Multi-view Panoptic Segmentation},\n" +
      "  author  = {Lee, Youngmin and Ko, Byungha and Yun, Guhnoo and Kim, Dong Hwan},\n" +
      "  journal = {arXiv preprint arXiv:2610.05911},\n" +
      "  year    = {2026}\n" +
      "}",
  },
  {
    id: "lee2025retrieval",
    tag: "IPIU",
    date: "2025-02-01", // 확인 필요: 월은 대략입니다
    title: "Retrieval-Driven Re-labeling for Zero-training Object Detection",
    authors: "Youngmin Lee, Byungha Ko, Jungho Lee, Donghwan Kim",
    venue: "37th Workshop on Image Processing and Image Understanding (IPIU), Jeju",
    links: [],
  },
  {
    id: "ko2023haptic",
    tag: "KSME",
    date: "2023-11-01", // 확인 필요: 월은 대략입니다
    title: "A Multi-Modal Haptic System for Vehicle Navigation",
    authors: "Byungha Ko, Jaeyoung Park",
    venue: "대한기계학회 (KSME), Incheon",
    links: [], // CV 의 GitHub 링크가 깨져 있어 비워 둠. 저장소 주소가 있으면 추가하세요.
  },
  {
    id: "hwang2023haptic",
    tag: "KSII",
    date: "2023-10-01", // 확인 필요: 월은 대략입니다
    title: "Haptic feedback for Material Information inside a Hand-held Container",
    authors: "Jaeho Hwang, Byungha Ko, Jaeyoung Park",
    venue: "한국인터넷정보학회 (KSII), Yeosu",
    links: [],
  },
];

/* sub 와 bullets 는 HTML 허용 */
const EXPERIENCE = [
  {
    when: "Jun 2024 – Present", // 확인 필요: CV(2025-04) 기준
    title: "Research Intern",
    sub: "Computer Vision and Image Processing Lab, Korea Institute of Science and Technology (KIST), Seoul",
    bullets: [
      "Image analysis and situation awareness with large multimodal language models.",
      "Designed a VLM pipeline for situation awareness and open-world object detection, identifying and interpreting novel objects in dynamic environments.",
      "Built a real-time egocentric vision system for object detection and situation understanding from head-mounted cameras.",
    ],
  },
  {
    when: "Jun 2023 – Jun 2024",
    title: "Research Intern",
    sub: "Human-System Interaction Research Lab, Hongik University, Seoul",
    bullets: [
      "A multi-modal haptic system for vehicle navigation.",
      "Designed a device and system that uses the moving tactile stroke method to render arbitrary nonlinear stimuli on a sparse actuator array.",
      "Built the circuit and the experimental setup with Arduino and Unity.",
    ],
  },
];

const EDUCATION = [
  {
    when: "Mar 2019 – Feb 2025",
    title: "B.S. in Computer Engineering",
    sub: "Hongik University, Seoul, Republic of Korea",
  },
];

/* text 는 HTML 허용 */
const AWARDS = [
  { year: "2023", text: "Top Prize, Graduation Project “VR Encounter-Type Haptic Keyboard”" },
  { year: "2022", text: "Completion, Data Creator Camp, National Information Society Agency (NIA)" },
];

const SKILLS = [
  { label: "Languages", items: ["Python", "C/C++", "C#", "JavaScript", "MySQL", "Verilog HDL"] },
  { label: "Frameworks", items: ["PyTorch", "TensorFlow", "OpenCV"] },
  { label: "Tools", items: ["Unity", "OpenGL"] },
];
