/* ==========================================================================
   data.js — 홈페이지의 모든 내용은 이 파일에서만 고칩니다.
   (index.html / style.css / main.js 는 건드릴 필요가 없습니다)

   SITE        이름·소속·링크 등 기본 정보 (null 인 링크는 아이콘/버튼이 숨겨짐)
   ABOUT_HTML  About 문단 (HTML 허용)
   INTERESTS   연구 관심사 목록 (HTML 허용)
   NEWS        소식. date 는 YYYY-MM-DD, 비어 있으면 섹션이 숨겨짐
   PUBS        논문. selected:true 인 것은 Selected 탭에, 전부는 All 탭에 표시
               (All 탭은 category 에 따라 International / Domestic / Preprints 순으로 나뉨)
   EXPERIENCE / EDUCATION / AWARDS / SKILLS
               비어 있는 섹션은 자동으로 숨겨집니다.

   출처: CV (2026-12). 성적·전화번호는 싣지 않습니다.
   ========================================================================== */

const SITE = {
  name: "Byungha Ko",
  position: "M.S. Student",
  affiliation: "Korea University · KIST",
  affiliationLink: "https://www.korea.ac.kr",
  // 수집 봇을 피하려고 메일 주소를 둘로 나눠 둡니다 (main.js 에서 합침)
  emailUser: "rhqo123",
  emailDomain: "gmail.com",
  github: "https://github.com/Rhqo",
  scholar: "https://scholar.google.com/citations?user=v0Fbc2oAAAAJ",
  linkedin: null,
  twitter: null,
  blog: null,
  cvLink: "assets/pdf/CV_Byungha_Ko.pdf", // 전화번호·성적을 뺀 웹용 사본
  portrait: "assets/img/profile.webp",
  updated: "2026-12-21",
};

const ABOUT_HTML = `
<p>I am an M.S. student in Computer Science and Engineering at
<a href="https://www.korea.ac.kr" target="_blank" rel="noopener">Korea University</a>, in the joint program with the
<a href="https://www.kist.re.kr" target="_blank" rel="noopener">Korea Institute of Science and Technology (KIST)</a>.
I am a student researcher at the Intelligence and Interaction Research Center, KIST, advised by Dr. Dong Hwan Kim.
Before that, I received my B.S. in Computer Engineering from
<a href="https://www.hongik.ac.kr" target="_blank" rel="noopener">Hongik University</a>.</p>
<p>I would like to gain a deep understanding of computer vision and deep learning, especially in 3D vision.
Recently, I have been particularly interested in how models reconstruct, represent, and understand 3D scenes
from images.</p>
<p><strong><em style="color:var(--heading)">I am looking for a Ph.D. position starting in Fall 2027.</em></strong></p>
`;

const INTERESTS = [
  "Computer Vision",
  "Deep Learning",
  "3D Scene Understanding",
];

/* 최신순으로 정렬되어 5개까지 보이고, 더 있으면 "Show all" 버튼이 생깁니다. html 은 HTML 허용.
   학회 소식의 월은 학회 개최 시기로 넣은 대략값입니다. */
const NEWS = [
  {
    date: "2026-12-02",
    html: "Selected as a 2026 <strong>KIST Future Foundation–KT&amp;G Scholar</strong>.",
  },
  {
    date: "2026-09-24",
    html: 'One paper on hierarchical 3D scene grouping has been accepted to <strong>NeurIPS 2026</strong>. <a href="#ko2026h2g">[paper]</a> <a href="https://github.com/Rhqo/H2G" target="_blank" rel="noopener">[code]</a>',
  },
  {
    date: "2026-07-01",
    html: 'Two papers on context-aware daily-life monitoring with egocentric vision and EEG have been accepted to <strong>EMBC 2026</strong>. <a href="#kim2026pebci">[paper 1]</a> <a href="#hyung2026arousal">[paper 2]</a>',
  },
  {
    date: "2025-09-01",
    html: "Started my M.S. at Korea University, in the joint program with KIST.",
  },
  {
    date: "2025-02-01",
    html: "Received my B.S. in Computer Engineering from Hongik University.",
  },
];

/* 논문
   category : "preprint" | "international" | "domestic" (둘 이상 있으면 소제목으로 나눠 표시)
   tag      : 왼쪽 꼬리표(학회 약칭). thumb 가 있으면 썸네일 위에 겹쳐 표시
   thumb    : 썸네일 그림 경로. 190×112 칸에 맞춰 잘리므로 같은 비율(약 1.7:1)로 준비
   date     : 정렬용 (YYYY-MM-DD). 월은 학회 개최 시기로 넣은 대략값
   links    : [{label, url}] 순서대로 버튼. 첫 링크가 제목 링크가 됨
   selected : true 면 Selected 탭에도 나오고, All 탭에서는 옅은 배경으로 강조됨
   footnote / abstract / bibtex / note / thumb 는 선택 사항 */
const PUBS = [
  {
    id: "lee2026every",
    category: "preprint",
    tag: "arXiv",
    date: "2026-10-05",
    title: "Every View Counts: View-Consistent Panoptic Quality for Multi-view Panoptic Segmentation",
    authors: "Youngmin Lee*, Byungha Ko*, Guhnoo Yun, Dong Hwan Kim",
    footnote: "* Equal contribution",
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
    id: "ko2026h2g",
    category: "international",
    selected: true,
    tag: "NeurIPS",
    date: "2026-12-01",
    title: "H2G: Hierarchy-Aware Hyperbolic Grouping for 3D Scenes",
    authors: "Byungha Ko*, Youngmin Lee*, Dong Hwan Kim",
    footnote: "* Equal contribution",
    venue: "Advances in Neural Information Processing Systems (NeurIPS), Sydney, Australia",
    links: [
      { label: "arXiv", url: "https://arxiv.org/abs/2605.11967" },
      { label: "GitHub", url: "https://github.com/Rhqo/H2G" },
    ],
    bibtex:
      "@inproceedings{ko2026h2g,\n" +
      "  title     = {H2G: Hierarchy-Aware Hyperbolic Grouping for 3D Scenes},\n" +
      "  author    = {Ko, Byungha and Lee, Youngmin and Kim, Dong Hwan},\n" +
      "  booktitle = {Advances in Neural Information Processing Systems},\n" +
      "  year      = {2026}\n" +
      "}",
  },
  {
    id: "kim2026pebci",
    category: "international",
    tag: "EMBC",
    date: "2026-07-02",
    title: "PeBCI: Vision-Guided Brain-Computer Interface for Context-Aware Neural Decoding in Daily Life",
    authors: "Ye-Sung Kim, Minsu Kim, Wooseok Hyung, Byungha Ko, Guhnoo Yun, Dong Hwan Kim, Chang-Hwan Im",
    venue: "48th Annual International Conference of the IEEE Engineering in Medicine and Biology Society (EMBC), Toronto, Canada",
    links: [],
  },
  {
    id: "hyung2026arousal",
    category: "international",
    tag: "EMBC",
    date: "2026-07-01",
    title: "Context-Aware Daily-Life Arousal Monitoring Using Egocentric Vision and EEG",
    authors: "Wooseok Hyung, Minsu Kim, Ye-Sung Kim, Joshua Lee, Byungha Ko, Guhnoo Yun, Dong Hwan Kim, Chang-Hwan Im",
    venue: "48th Annual International Conference of the IEEE Engineering in Medicine and Biology Society (EMBC), Toronto, Canada",
    links: [],
  },
  {
    id: "jang2024foot",
    category: "international",
    tag: "APIC-IST",
    date: "2024-07-01",
    title: "Haptic Feedback to the Foot for Realistic Walking Experience in Virtual Environments",
    authors: "Jaesuk Jang, Byungha Ko, Jaeyoung Park",
    venue: "19th Asia Pacific International Conference on Information Science and Technology (APIC-IST), Takamatsu, Japan",
    links: [],
  },
  {
    id: "ko2026tomato",
    category: "domestic",
    tag: "KRoC",
    date: "2026-02-01",
    title: "Tomato Plant Structure Analysis System using Multimodal Feature Splatting for Automated Tomato Harvesting Robot",
    authors: "Byungha Ko, Yeonuk Kim, Guhnoo Yun, Seong Hun Jo, Seung-Won Kim, Dong Hwan Kim",
    venue: "21st Korea Robotics Society Annual Conference (KRoC), Pyeongchang",
    links: [],
  },
  {
    id: "lee2025retrieval",
    category: "domestic",
    tag: "IPIU",
    date: "2025-02-01",
    title: "Retrieval-Driven Re-labeling for Zero-training Object Detection",
    authors: "Youngmin Lee, Byungha Ko, Jungho Lee, Dong Hwan Kim",
    venue: "37th Workshop on Image Processing and Image Understanding (IPIU), Jeju",
    links: [],
  },
  {
    id: "ko2023haptic",
    category: "domestic",
    tag: "KSME",
    date: "2023-11-01",
    title: "A Multi-Modal Haptic System for Vehicle Navigation",
    authors: "Byungha Ko, Jaeyoung Park",
    venue: "Korean Society of Mechanical Engineers (KSME) Annual Meeting, Incheon",
    links: [],
  },
  {
    id: "hwang2023haptic",
    category: "domestic",
    tag: "KSII",
    date: "2023-10-01",
    title: "Haptic feedback for Material Information inside a Hand-held Container",
    authors: "Jaeho Hwang, Byungha Ko, Jaeyoung Park",
    venue: "Korean Society for Internet Information (KSII) Fall Conference, Yeosu",
    links: [],
  },
];

/* sub 와 bullets 는 HTML 허용. 항목마다 한 줄 요약만 둡니다. */
const EXPERIENCE = [
  {
    when: "Sep 2025 – Present",
    title: "M.S. Student Researcher",
    sub: "Intelligence and Interaction Research Center, Korea Institute of Science and Technology (KIST)<br>Advisor: Dr. Dong Hwan Kim",
    bullets: [
      "Developed a 3D feature field that groups scenes hierarchically, from object parts to whole objects, in a single hyperbolic embedding space.",
    ],
  },
  {
    when: "Jun 2024 – Aug 2025",
    title: "Research Intern",
    sub: "Intelligence and Interaction Research Center, KIST<br>Advisor: Dr. Dong Hwan Kim",
    bullets: [
      "Built a VLM pipeline for situation awareness and open-world object detection, and a real-time egocentric vision system.",
    ],
  },
  {
    when: "Jun 2023 – Jun 2024",
    title: "Undergraduate Research Intern",
    sub: "Human-System Interaction Research Lab, Hongik University<br>Advisor: Prof. Jaeyoung Park",
    bullets: ["Designed a tactile navigation device for vehicles with a sparse actuator array."],
  },
];

const EDUCATION = [
  {
    when: "Sep 2025 – Present",
    title: "M.S. in Computer Science and Engineering",
    sub: "Korea University, Seoul, Republic of Korea<br>Joint program with the Korea Institute of Science and Technology (KIST)",
  },
  {
    when: "Mar 2019 – Feb 2025",
    title: "B.S. in Computer Engineering",
    sub: "Hongik University, Seoul, Republic of Korea",
  },
];

/* text 와 detail 은 HTML 허용. detail 은 선택 사항으로, 제목 아래 줄에 들여써서 표시됩니다. */
const AWARDS = [
  {
    year: "2026",
    text: "KIST Future Foundation–KT&amp;G Scholar (Scholarship Award)",
    detail: "Selected as a 2026 scholar for academic and research achievements.",
  },
  { year: "2023", text: "Top Prize, Graduation Project “VR Encounter-Type Haptic Keyboard”" },
];

const SKILLS = [
  { label: "3D Vision", items: ["NeRF", "3D Gaussian Splatting (Nerfstudio, gsplat)", "COLMAP"] },
  { label: "Languages", items: ["Python", "C/C++", "C#"] },
  { label: "Frameworks & Tools", items: ["PyTorch", "TensorFlow", "OpenCV", "Unity", "OpenGL"] },
];
