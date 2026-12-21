/* ==========================================================================
   main.js — data.js 의 내용을 화면에 그립니다. 내용 수정은 data.js 에서 하세요.
   ========================================================================== */
(function () {
  "use strict";

  /* Icons: Font Awesome Free 6 (https://fontawesome.com), CC BY 4.0 */
  const ICONS = {
    email: "<svg viewBox=\"0 0 512 512\" aria-hidden=\"true\"><path d=\"M48 64C21.5 64 0 85.5 0 112c0 15.1 7.1 29.3 19.2 38.4L236.8 313.6c11.4 8.5 27 8.5 38.4 0L492.8 150.4c12.1-9.1 19.2-23.3 19.2-38.4c0-26.5-21.5-48-48-48H48zM0 176V384c0 35.3 28.7 64 64 64H448c35.3 0 64-28.7 64-64V176L294.4 339.2c-22.8 17.1-54 17.1-76.8 0L0 176z\"/></svg>",
    scholar: "<svg viewBox=\"0 0 512 512\" aria-hidden=\"true\"><path d=\"M256 32L16 176l240 144 200-120v176h40V176L256 32zM120 320v96c0 26.5 60.9 64 136 64s136-37.5 136-64v-96l-136 81.6L120 320z\"/></svg>",
    github: "<svg viewBox=\"0 0 496 512\" aria-hidden=\"true\"><path d=\"M165.9 397.4c0 2-2.3 3.6-5.2 3.6-3.3.3-5.6-1.3-5.6-3.6 0-2 2.3-3.6 5.2-3.6 3-.3 5.6 1.3 5.6 3.6zm-31.1-4.5c-.7 2 1.3 4.3 4.3 4.9 2.6 1 5.6 0 6.2-2s-1.3-4.3-4.3-5.2c-2.6-.7-5.5.3-6.2 2.3zm44.2-1.7c-2.9.7-4.9 2.6-4.6 4.9.3 2 2.9 3.3 5.9 2.6 2.9-.7 4.9-2.6 4.6-4.6-.3-1.9-3-3.2-5.9-2.9zM244.8 8C106.1 8 0 113.3 0 252c0 110.9 69.8 205.8 169.5 239.2 12.8 2.3 17.3-5.6 17.3-12.1 0-6.2-.3-40.4-.3-61.4 0 0-70 15-84.7-29.8 0 0-11.4-29.1-27.8-36.6 0 0-22.9-15.7 1.6-15.4 0 0 24.9 2 38.6 25.8 21.9 38.6 58.6 27.5 72.9 20.9 2.3-16 8.8-27.1 16-33.7-55.9-6.2-112.3-14.3-112.3-110.5 0-27.5 7.6-41.3 23.6-58.9-2.6-6.5-11.1-33.3 2.6-67.9 20.9-6.5 69 27 69 27 20-5.6 41.5-8.5 62.8-8.5s42.8 2.9 62.8 8.5c0 0 48.1-33.6 69-27 13.7 34.7 5.2 61.4 2.6 67.9 16 17.7 25.8 31.5 25.8 58.9 0 96.5-58.9 104.2-114.8 110.5 9.2 7.9 17 22.9 17 46.4 0 33.7-.3 75.4-.3 83.6 0 6.5 4.6 14.4 17.3 12.1C428.2 457.8 496 362.9 496 252 496 113.3 383.5 8 244.8 8z\"/></svg>",
    linkedin: "<svg viewBox=\"0 0 448 512\" aria-hidden=\"true\"><path d=\"M100.28 448H7.4V148.9h92.88zM53.79 108.1C24.09 108.1 0 83.5 0 53.8a53.79 53.79 0 0 1 107.58 0c0 29.7-24.1 54.3-53.79 54.3zM447.9 448h-92.68V302.4c0-34.7-.7-79.2-48.29-79.2-48.29 0-55.69 37.7-55.69 76.7V448h-92.78V148.9h89.08v40.8h1.3c12.4-23.5 42.69-48.3 87.88-48.3 94 0 111.28 61.9 111.28 142.3V448z\"/></svg>",
    twitter: "<svg viewBox=\"0 0 512 512\" aria-hidden=\"true\"><path d=\"M389.2 48h70.6L305.6 224.2 487 464H345L233.7 318.6 106.5 464H35.8L200.7 275.5 26.8 48H172.4L272.9 180.9 389.2 48zM364.4 421.8h39.1L151.1 88h-42L364.4 421.8z\"/></svg>",
    blog: "<svg viewBox=\"0 0 512 512\" aria-hidden=\"true\"><path d=\"M192 32c0 17.7 14.3 32 32 32c123.7 0 224 100.3 224 224c0 17.7 14.3 32 32 32s32-14.3 32-32C512 128.9 383.1 0 224 0c-17.7 0-32 14.3-32 32zm0 96c0 17.7 14.3 32 32 32c70.7 0 128 57.3 128 128c0 17.7 14.3 32 32 32s32-14.3 32-32c0-106-86-192-192-192c-17.7 0-32 14.3-32 32zM96 144c0-26.5-21.5-48-48-48S0 117.5 0 144V368c0 79.5 64.5 144 144 144s144-64.5 144-144s-64.5-144-144-144H128v96h16c26.5 0 48 21.5 48 48s-21.5 48-48 48s-48-21.5-48-48V144z\"/></svg>",
    cv: "<svg viewBox=\"0 0 384 512\" aria-hidden=\"true\"><path d=\"M64 0C28.7 0 0 28.7 0 64V448c0 35.3 28.7 64 64 64H320c35.3 0 64-28.7 64-64V160H256c-17.7 0-32-14.3-32-32V0H64zM256 0V128H384L256 0zM80 64h64c8.8 0 16 7.2 16 16s-7.2 16-16 16H80c-8.8 0-16-7.2-16-16s7.2-16 16-16zm0 64h64c8.8 0 16 7.2 16 16s-7.2 16-16 16H80c-8.8 0-16-7.2-16-16s7.2-16 16-16zm16 96H288c17.7 0 32 14.3 32 32v64c0 17.7-14.3 32-32 32H96c-17.7 0-32-14.3-32-32V256c0-17.7 14.3-32 32-32z\"/></svg>",
    moon: "<svg viewBox=\"0 0 384 512\" aria-hidden=\"true\"><path d=\"M223.5 32C100 32 0 132.3 0 256S100 480 223.5 480c60.6 0 115.5-24.2 155.8-63.4c5-4.9 6.3-12.5 3.1-18.7s-10.1-9.7-17-8.5c-9.8 1.7-19.8 2.6-30.1 2.6c-96.9 0-175.5-78.8-175.5-176c0-65.8 36-123.1 89.3-153.3c6.1-3.5 9.2-10.5 7.7-17.3s-7.3-11.9-14.3-12.5c-6.3-.5-12.6-.8-19-.8z\"/></svg>",
    sun: "<svg viewBox=\"0 0 512 512\" aria-hidden=\"true\"><path d=\"M361.5 1.2c5 2.1 8.6 6.6 9.6 11.9L391 121l107.9 19.8c5.3 1 9.8 4.6 11.9 9.6s1.5 10.7-1.6 15.2L446.9 256l62.3 90.3c3.1 4.5 3.7 10.2 1.6 15.2s-6.6 8.6-11.9 9.6L391 391 371.1 498.9c-1 5.3-4.6 9.8-9.6 11.9s-10.7 1.5-15.2-1.6L256 446.9l-90.3 62.3c-4.5 3.1-10.2 3.7-15.2 1.6s-8.6-6.6-9.6-11.9L121 391 13.1 371.1c-5.3-1-9.8-4.6-11.9-9.6s-1.5-10.7 1.6-15.2L65.1 256 2.8 165.7c-3.1-4.5-3.7-10.2-1.6-15.2s6.6-8.6 11.9-9.6L121 121 140.9 13.1c1-5.3 4.6-9.8 9.6-11.9s10.7-1.5 15.2 1.6L256 65.1 346.3 2.8c4.5-3.1 10.2-3.7 15.2-1.6zM160 256a96 96 0 1 1 192 0 96 96 0 1 1 -192 0zm224 0a128 128 0 1 0 -256 0 128 128 0 1 0 256 0z\"/></svg>",
  };

  /* ---------- helpers ---------- */

  const $ = (id) => document.getElementById(id);

  function esc(s) {
    return String(s == null ? "" : s)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function h(tag, cls, html) {
    const n = document.createElement(tag);
    if (cls) n.className = cls;
    if (html != null) n.innerHTML = html;
    return n;
  }

  function isExternal(url) {
    return /^https?:\/\//.test(url);
  }

  function linkAttrs(url) {
    return 'href="' + esc(url) + '"' + (isExternal(url) ? ' target="_blank" rel="noopener"' : "");
  }

  const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];

  function monthYear(iso) {
    const m = /^(\d{4})-(\d{2})/.exec(iso || "");
    return m ? MONTHS[Number(m[2]) - 1] + " " + m[1] : esc(iso);
  }

  function hide(id) {
    const s = $(id);
    if (s) s.hidden = true;
  }

  function flash(btn, text) {
    const orig = btn.dataset.label || btn.textContent;
    btn.dataset.label = orig;
    btn.textContent = text;
    clearTimeout(btn._t);
    btn._t = setTimeout(function () {
      btn.textContent = orig;
    }, 1600);
  }

  /* ---------- sidebar ---------- */

  function renderSidebar() {
    const side = $("sidebar");
    if (!side) return;

    const social = [
      '<a href="#" data-email title="Email" aria-label="Email">' + ICONS.email + "</a>",
    ];
    [
      ["scholar", "Google Scholar"],
      ["github", "GitHub"],
      ["linkedin", "LinkedIn"],
      ["twitter", "X (Twitter)"],
      ["blog", "Blog"],
      ["cvLink", "CV (PDF)", "cv"],
    ].forEach(function (it) {
      const url = SITE[it[0]];
      if (!url) return;
      social.push(
        "<a " + linkAttrs(url) + ' title="' + it[1] + '" aria-label="' + it[1] + '">' +
          ICONS[it[2] || it[0]] + "</a>"
      );
    });

    const affiliation = SITE.affiliationLink
      ? "<a " + linkAttrs(SITE.affiliationLink) + ">" + esc(SITE.affiliation) + "</a>"
      : esc(SITE.affiliation);

    side.innerHTML =
      '<img class="avatar" src="' + esc(SITE.portrait) + '" alt="' + esc(SITE.name) + '" width="148" height="148">' +
      "<h1>" + esc(SITE.name) + "</h1>" +
      (SITE.position ? '<p class="position">' + esc(SITE.position) + "</p>" : "") +
      (SITE.affiliation ? '<p class="affiliation">' + affiliation + "</p>" : "") +
      '<p class="email mono"><a href="#" data-email data-email-text></a></p>' +
      '<div class="social">' + social.join("") + "</div>" +
      '<ul class="side-nav" id="side-nav"></ul>' +
      '<button class="theme-toggle" id="theme-toggle" type="button"></button>';
  }

  /* 숨겨지지 않은 섹션만으로 내비게이션을 만든다 (사이드바 + 모바일 상단 바) */
  function renderNav() {
    const items = [];
    document.querySelectorAll("section.block[data-nav]").forEach(function (s) {
      if (!s.hidden) items.push({ href: "#" + s.id, label: s.dataset.nav });
    });
    if (SITE.blog) items.push({ href: SITE.blog, label: "Blog", ext: true });

    const links = items
      .map(function (it) {
        return '<a href="' + esc(it.href) + '"' + (it.ext ? ' class="ext"' : "") + ">" + esc(it.label) + "</a>";
      });

    const side = $("side-nav");
    if (side) side.innerHTML = links.map(function (a) { return "<li>" + a + "</li>"; }).join("");

    const top = h("nav", "topnav", links.join(""));
    top.setAttribute("aria-label", "Sections");
    document.body.insertBefore(top, document.body.firstChild);

    /* 현재 보고 있는 섹션을 사이드바에서 강조 */
    if (!side || !("IntersectionObserver" in window)) return;
    const byId = {};
    side.querySelectorAll('a[href^="#"]').forEach(function (a) {
      byId[a.getAttribute("href").slice(1)] = a;
    });
    const io = new IntersectionObserver(
      function (entries) {
        entries.forEach(function (e) {
          if (!e.isIntersecting || !byId[e.target.id]) return;
          Object.keys(byId).forEach(function (k) {
            byId[k].classList.toggle("active", k === e.target.id);
          });
        });
      },
      { rootMargin: "-15% 0px -70% 0px" }
    );
    Object.keys(byId).forEach(function (id) {
      io.observe($(id));
    });
  }

  /* ---------- about / interests / news ---------- */

  function renderAbout() {
    const body = $("about-body");
    if (body) {
      body.className = "prose";
      body.innerHTML = ABOUT_HTML;
    }

    const actions = $("about-actions");
    if (actions) {
      [
        ["Blog", SITE.blog],
        ["CV (PDF)", SITE.cvLink],
        ["Google Scholar", SITE.scholar],
        ["GitHub", SITE.github],
      ].forEach(function (it) {
        if (it[1]) actions.insertAdjacentHTML("beforeend", '<a class="btn" ' + linkAttrs(it[1]) + ">" + it[0] + "</a>");
      });
    }

    if (!INTERESTS.length) return hide("interests");
    $("interests-body").innerHTML =
      '<ul class="prose">' + INTERESTS.map(function (i) { return "<li>" + i + "</li>"; }).join("") + "</ul>";
  }

  function renderNews() {
    if (!NEWS.length) return hide("news");
    const LIMIT = 5;
    const items = NEWS.slice().sort(function (a, b) { return b.date.localeCompare(a.date); });
    const body = $("news-body");
    const box = h("div", "news prose");
    const ul = h("ul");
    box.appendChild(ul);
    body.appendChild(box);

    let expanded = false;
    function draw() {
      ul.innerHTML = (expanded ? items : items.slice(0, LIMIT))
        .map(function (n) {
          return '<li><span class="when mono">' + monthYear(n.date) + "</span><span>" + n.html + "</span></li>";
        })
        .join("");
    }
    draw();

    if (items.length > LIMIT) {
      const more = h("button", "link-btn", "Show all " + items.length + " items");
      more.type = "button";
      more.setAttribute("aria-expanded", "false");
      more.addEventListener("click", function () {
        expanded = !expanded;
        more.textContent = expanded ? "Show fewer" : "Show all " + items.length + " items";
        more.setAttribute("aria-expanded", String(expanded));
        draw();
      });
      body.appendChild(more);
    }
  }

  /* ---------- publications ---------- */

  function highlightMe(authors) {
    return esc(authors).split(esc(SITE.name)).join('<span class="me">' + esc(SITE.name) + "</span>");
  }

  function togglePanel(label, panel, row, main) {
    const btn = h("button", "btn", label);
    btn.type = "button";
    btn.setAttribute("aria-expanded", "false");
    btn.addEventListener("click", function () {
      const open = panel.classList.toggle("open");
      btn.setAttribute("aria-expanded", String(open));
    });
    row.appendChild(btn);
    main.appendChild(panel);
  }

  function pubItem(p, opts) {
    const li = h("li");
    if (opts.anchor && p.id) li.id = p.id;

    const row = h("div", "pub" + (p.thumb ? " has-thumb" : "") + (opts.markSelected && p.selected ? " is-selected" : ""));
    const href = p.links && p.links.length ? p.links[0].url : null;
    const tag = p.tag ? '<span class="pub-tag">' + esc(p.tag) + "</span>" : "";

    if (p.thumb) {
      row.appendChild(
        h("div", "pub-thumb", '<img src="' + esc(p.thumb) + '" alt="" loading="lazy" width="190" height="112">' + tag)
      );
    } else if (tag) {
      row.insertAdjacentHTML("beforeend", tag);
    }

    const main = h("div", "pub-main");
    main.appendChild(
      h("div", "pub-title", href ? "<a " + linkAttrs(href) + ">" + esc(p.title) + "</a>" : esc(p.title))
    );
    if (p.authors) {
      main.appendChild(
        h("div", "pub-authors", highlightMe(p.authors) +
          (p.footnote ? ' <span class="pub-footnote">(' + esc(p.footnote) + ")</span>" : ""))
      );
    }

    const venue = [p.venue, (p.date || "").slice(0, 4)].filter(Boolean).map(esc).join(", ");
    if (venue || p.note) {
      main.appendChild(
        h("div", "pub-venue", venue + (p.note ? ' <span class="pub-note">' + esc(p.note) + "</span>" : ""))
      );
    }

    const links = h("div", "pub-links");
    (p.links || []).forEach(function (l) {
      links.insertAdjacentHTML("beforeend", '<a class="btn" ' + linkAttrs(l.url) + ">" + esc(l.label) + "</a>");
    });
    const panels = h("div");
    if (p.abstract) {
      togglePanel("Abstract", h("div", "pub-extra", "<p>" + esc(p.abstract) + "</p>"), links, panels);
    }
    if (p.bibtex) {
      const panel = h("div", "pub-extra");
      panel.appendChild(h("pre", null, esc(p.bibtex)));
      const copy = h("button", "btn", "Copy BibTeX");
      copy.type = "button";
      copy.addEventListener("click", function () {
        navigator.clipboard.writeText(p.bibtex).then(
          function () { flash(copy, "Copied!"); },
          function () { flash(copy, "Copy failed"); }
        );
      });
      panel.appendChild(copy);
      togglePanel("BibTeX", panel, links, panels);
    }
    if (links.childNodes.length) main.appendChild(links);
    if (panels.childNodes.length) main.appendChild(panels);

    row.appendChild(main);
    li.appendChild(row);
    return li;
  }

  const GROUP_LABELS = { preprint: "Preprints", international: "International", domestic: "Domestic" };
  const GROUP_ORDER = ["preprint", "international", "domestic"];

  function groupRank(key) {
    const i = GROUP_ORDER.indexOf(key);
    return i === -1 ? GROUP_ORDER.length : i;
  }

  function renderPubs() {
    if (!PUBS.length) return hide("publications");
    const root = $("pubs-body");
    const sorted = PUBS.slice().sort(function (a, b) { return (b.date || "").localeCompare(a.date || ""); });
    const selected = sorted.filter(function (p) { return p.selected; });
    const useTabs = selected.length > 0 && selected.length < sorted.length;

    /* 전체 목록: category 가 둘 이상이면 소제목으로 나누고, 아니면 연도 구분선을 넣는다 */
    const allList = h("div");
    const groups = [];
    sorted.forEach(function (p) {
      const key = p.category || "";
      let g = groups.filter(function (x) { return x.key === key; })[0];
      if (!g) groups.push((g = { key: key, items: [] }));
      g.items.push(p);
    });
    groups.sort(function (a, b) { return groupRank(a.key) - groupRank(b.key); });
    const grouped = groups.length > 1;

    groups.forEach(function (g) {
      if (grouped) allList.appendChild(h("h3", "pub-group", esc(GROUP_LABELS[g.key] || g.key || "Other")));
      const ul = h("ul", "pubs");
      let lastYear = null;
      g.items.forEach(function (p) {
        const y = (p.date || "").slice(0, 4);
        if (!grouped && y && y !== lastYear) {
          const mark = h("li", "year-mark", y);
          mark.setAttribute("aria-hidden", "true");
          ul.appendChild(mark);
          lastYear = y;
        }
        ul.appendChild(pubItem(p, { anchor: true, markSelected: useTabs }));
      });
      allList.appendChild(ul);
    });

    if (!useTabs) {
      root.appendChild(allList);
    } else {
      const selList = h("ul", "pubs");
      selected.forEach(function (p) { selList.appendChild(pubItem(p, {})); });

      const tabs = h("div", "pub-tabs");
      const tSel = h("button", "pub-tab", "Selected");
      const tAll = h("button", "pub-tab", "All");
      tSel.type = tAll.type = "button";
      tabs.appendChild(tSel);
      tabs.appendChild(h("span", "sep", "|"));
      tabs.appendChild(tAll);

      const setMode = function (all) {
        tSel.classList.toggle("active", !all);
        tAll.classList.toggle("active", all);
        tSel.setAttribute("aria-pressed", String(!all));
        tAll.setAttribute("aria-pressed", String(all));
        selList.hidden = all;
        allList.hidden = !all;
      };
      tSel.addEventListener("click", function () { setMode(false); });
      tAll.addEventListener("click", function () { setMode(true); });

      root.appendChild(tabs);
      root.appendChild(selList);
      root.appendChild(allList);
      setMode(false);

      /* #논문id 로 들어오면 All 탭을 열어 해당 논문을 보여 준다 */
      const resolveHash = function () {
        const target = location.hash ? $(location.hash.slice(1)) : null;
        if (target && allList.contains(target)) {
          setMode(true);
          target.scrollIntoView({ block: "start" });
        }
      };
      window.addEventListener("hashchange", resolveHash);
      /* 같은 #링크를 다시 눌러도(해시가 안 바뀌어도) 동작하도록 */
      document.addEventListener("click", function (e) {
        if (e.target.closest && e.target.closest('a[href^="#"]')) setTimeout(resolveHash, 0);
      });
      resolveHash();
    }
  }

  /* ---------- experience / education / awards / skills ---------- */

  function renderEntries(sectionId, bodyId, list) {
    if (!list.length) return hide(sectionId);
    const body = $(bodyId);
    list.forEach(function (e) {
      const entry = h("div", "entry");
      entry.appendChild(h("div", "when mono", esc(e.when)));
      const b = h("div", "entry-body prose");
      b.appendChild(h("div", "entry-title", esc(e.title)));
      if (e.sub) b.appendChild(h("div", "entry-sub", e.sub));
      if (e.bullets && e.bullets.length) {
        b.appendChild(h("ul", null, e.bullets.map(function (x) { return "<li>" + x + "</li>"; }).join("")));
      }
      entry.appendChild(b);
      body.appendChild(entry);
    });
  }

  function renderAwards() {
    if (!AWARDS.length) return hide("awards");
    $("awards-body").innerHTML =
      '<ul class="plain prose">' +
      AWARDS.map(function (a) {
        return (
          '<li><span class="when mono">' + esc(a.year) + "</span><div>" +
          '<div class="award-title">' + a.text + "</div>" +
          (a.detail ? '<div class="award-detail">' + a.detail + "</div>" : "") +
          "</div></li>"
        );
      }).join("") +
      "</ul>";
  }

  function renderSkills() {
    if (!SKILLS.length) return hide("skills");
    $("skills-body").innerHTML =
      '<dl class="skills">' +
      SKILLS.map(function (s) {
        return "<div><dt>" + esc(s.label) + "</dt><dd>" + s.items.map(esc).join(" · ") + "</dd></div>";
      }).join("") +
      "</dl>";
  }

  /* ---------- footer / email / theme ---------- */

  function renderFooter() {
    const f = $("footer");
    if (!f) return;
    f.innerHTML =
      "<span>© " + new Date().getFullYear() + " " + esc(SITE.name) + "</span>" +
      (SITE.updated ? "<span>Last updated " + monthYear(SITE.updated) + "</span>" : "") +
      '<span>Layout after <a href="https://github.com/yaoyao-liu/minimal-light" target="_blank" rel="noopener">Minimal Light</a>' +
      ' and <a href="https://doranlyong.github.io/" target="_blank" rel="noopener">Guhnoo Yun</a>’s homepage</span>';
  }

  function initEmail() {
    const addr = SITE.emailUser + "@" + SITE.emailDomain;
    document.querySelectorAll("[data-email]").forEach(function (a) {
      a.href = "mailto:" + addr;
      if (a.hasAttribute("data-email-text")) a.textContent = addr;
    });
  }

  function initTheme() {
    const btn = $("theme-toggle");
    if (!btn) return;
    const root = document.documentElement;
    function label() {
      const dark = root.getAttribute("data-theme") === "dark";
      btn.innerHTML = dark ? ICONS.sun + "Light mode" : ICONS.moon + "Dark mode";
    }
    btn.addEventListener("click", function () {
      const next = root.getAttribute("data-theme") === "dark" ? "light" : "dark";
      root.setAttribute("data-theme", next);
      try {
        localStorage.setItem("theme", next);
      } catch (e) {}
      label();
    });
    label();
  }

  /* ---------- boot ---------- */

  document.addEventListener("DOMContentLoaded", function () {
    renderSidebar();
    renderAbout();
    renderNews();
    renderPubs();
    renderEntries("experience", "experience-body", EXPERIENCE);
    renderEntries("education", "education-body", EDUCATION);
    renderAwards();
    renderSkills();
    renderNav(); // 섹션 숨김 여부가 정해진 뒤에
    renderFooter();
    initEmail();
    initTheme();
  });
})();
