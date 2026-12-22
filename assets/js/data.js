const SITE = {
  name: "Byungha Ko",
  position: "M.S. Student",
  affiliation: "Korea University · KIST",
  affiliationLink: "https://www.korea.ac.kr",
  emailUser: "rhqo123",
  emailDomain: "gmail.com",
  github: "https://github.com/Rhqo",
  scholar: "https://scholar.google.com/citations?user=v0Fbc2oAAAAJ",
  linkedin: null,
  twitter: null,
  blog: null,
  cvLink: "assets/pdf/CV_Byungha_Ko.pdf",
  portrait: "assets/img/profile.webp",
  updated: "2026-12-22",
};

const ABOUT_HTML = `
<p>I am an M.S. student in Computer Science and Engineering at
<a href="https://www.korea.ac.kr" target="_blank" rel="noopener">Korea University</a>, in the joint program with the
<a href="https://www.kist.re.kr" target="_blank" rel="noopener">Korea Institute of Science and Technology (KIST)</a>.
I am a student researcher at the Intelligence and Interaction Research Center, KIST, advised by Dr. Dong Hwan Kim.
Before that, I received my B.S. in Computer Engineering from
<a href="https://www.hongik.ac.kr" target="_blank" rel="noopener">Hongik University</a>.</p>
<p>My research interests lie in computer vision and deep learning, especially 3D vision.
Recently, I have been particularly interested in how models reconstruct, represent, and understand 3D scenes
from images.</p>
<p><strong><em style="color:var(--heading)">I am looking for a Ph.D. position starting in Fall 2027.</em></strong></p>
`;

const INTERESTS = [
  "Computer Vision",
  "Deep Learning",
  "3D Scene Understanding",
];

const NEWS = [
  {
    date: "2026-12-02",
    html: "Selected as a 2026 <strong>KIST Future Foundation-KT&amp;G Scholar</strong>.",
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
    venue: "48th Annual International Conference of the IEEE Engineering in Medicine and Biology Society (EMBC), Late-Breaking Research Abstract, Toronto, Canada",
    links: [],
  },
  {
    id: "hyung2026arousal",
    category: "international",
    tag: "EMBC",
    date: "2026-07-01",
    title: "Context-Aware Daily-Life Arousal Monitoring Using Egocentric Vision and EEG",
    authors: "Wooseok Hyung, Minsu Kim, Ye-Sung Kim, Joshua Lee, Byungha Ko, Guhnoo Yun, Dong Hwan Kim, Chang-Hwan Im",
    venue: "48th Annual International Conference of the IEEE Engineering in Medicine and Biology Society (EMBC), Late-Breaking Research Abstract, Toronto, Canada",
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

const PATENTS = [
  {
    year: "2025",
    text: "Image-Based Hierarchical Plant Structure Segmentation for Plant Phenotyping",
    detail: "Korean Patent Application No. 10-2025-0212596",
  },
];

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

const AWARDS = [
  {
    year: "2026",
    text: "KIST Future Foundation-KT&amp;G Scholar (Scholarship Award)",
    detail: "Selected as a 2026 scholar for academic and research achievements.",
  },
  { year: "2023", text: "Top Prize, Graduation Project \"VR Encounter-Type Haptic Keyboard\"" },
];

const SKILLS = [
  { label: "3D Vision", items: ["NeRF", "3D Gaussian Splatting (Nerfstudio, gsplat)", "COLMAP", "Open3D"] },
  { label: "Languages", items: ["Python", "C/C++", "C#"] },
  { label: "Frameworks & Tools", items: ["PyTorch", "TensorFlow", "Hugging Face", "OpenCV", "FAISS", "Weights & Biases"] },
  { label: "Simulation & Graphics", items: ["Unity", "MuJoCo", "OpenGL"] },
];
