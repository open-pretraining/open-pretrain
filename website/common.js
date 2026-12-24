"use strict";
(() => {
  const $ = (id) => document.getElementById(id);

  const readStorage = (key) => {
    try {
      return window.localStorage.getItem(key);
    } catch (_) {
      return null;
    }
  };

  const writeStorage = (key, val) => {
    try {
      window.localStorage.setItem(key, val);
    } catch (_) {
      // Blocked or unavailable localStorage; continue cleanly in-memory.
    }
  };

  const esc = (v) =>
    String(v)
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;");

  /* ---------- Formatters ---------- */
  const fmtMoney = (x) => {
    if (!Number.isFinite(x)) return "—";
    if (x < 0) return "−" + fmtMoney(-x);
    if (x >= 1e6) return "$" + (x / 1e6).toFixed(2) + "M";
    if (x >= 1e3) return "$" + Math.round(x).toLocaleString();
    return "$" + x.toFixed(2);
  };

  const fmtParams = (b) => {
    if (b >= 1000) return (b / 1000).toFixed(2) + " T";
    if (b >= 0.9995) return b.toFixed(b >= 10 ? 0 : 2) + " B";
    return Math.round(b * 1000) + " M";
  };

  const fmtTokens = (t) => {
    if (t >= 1) return t.toFixed(t >= 10 ? 1 : 2) + " T";
    return (t * 1000).toFixed(t * 1000 >= 10 ? 0 : 1) + " B";
  };

  const fmtSci = (x) => {
    if (!Number.isFinite(x) || x <= 0) return "0";
    const exp = Math.floor(Math.log10(x));
    const mant = x / Math.pow(10, exp);
    return `${mant.toFixed(2)} × 10<sup>${exp}</sup>`;
  };

  const fmtSciPlain = (x) => {
    if (!Number.isFinite(x) || x <= 0) return "0";
    const exp = Math.floor(Math.log10(x));
    const mant = x / Math.pow(10, exp);
    return `${mant.toFixed(2)}e${exp}`;
  };

  const fmtDuration = (hours) => {
    if (!Number.isFinite(hours)) return "—";
    if (hours < 1) return (hours * 60).toFixed(1) + " min";
    if (hours < 48) return hours.toFixed(1) + " hrs";
    return (hours / 24).toFixed(1) + " days";
  };

  const fmtGb = (bytes) => {
    const gb = bytes / 1024 ** 3;
    if (gb >= 1024) return (gb / 1024).toFixed(2) + " TiB";
    return gb.toFixed(2) + " GiB";
  };

  const fmtSignedPct = (base, cur) => {
    if (!Number.isFinite(base) || !Number.isFinite(cur)) return "—";
    if (Math.abs(base) < 1e-12) return Math.abs(cur) < 1e-12 ? "0%" : "new";
    const pct = ((cur - base) / Math.abs(base)) * 100;
    if (Math.abs(pct) < 0.05) return "0.0%";
    return `${pct > 0 ? "+" : "−"}${Math.abs(pct).toFixed(1)}%`;
  };

  /* ---------- Debounced Screen-Reader Announcer ---------- */
  let srTimer = 0;
  let srEl = null;
  const ensureSrRegion = () => {
    if (!srEl) {
      srEl = document.getElementById("srAnnounce");
      if (!srEl) {
        srEl = document.createElement("div");
        srEl.id = "srAnnounce";
        srEl.className = "sr-only";
        srEl.setAttribute("role", "status");
        srEl.setAttribute("aria-live", "polite");
        srEl.setAttribute("aria-atomic", "true");
        document.body.appendChild(srEl);
      }
    }
    return srEl;
  };

  const announce = (text, delayMs = 350) => {
    const el = ensureSrRegion();
    if (srTimer) window.clearTimeout(srTimer);
    if (delayMs <= 0) {
      el.textContent = text;
      return;
    }
    srTimer = window.setTimeout(() => {
      srTimer = 0;
      el.textContent = text;
    }, delayMs);
  };

  /* ---------- Theme & Collapsible Mobile Navigation ---------- */
  const initChrome = () => {
    const themeBtn = $("themeToggle");
    const syncThemeBtn = () => {
      if (!themeBtn) return;
      const isLight = document.documentElement.getAttribute("data-theme") === "light";
      themeBtn.setAttribute("aria-pressed", String(isLight));
      themeBtn.textContent = isLight ? "Dark mode" : "Light mode";
    };
    const savedTheme = readStorage("op-theme");
    if (savedTheme === "light" || savedTheme === "dark") {
      document.documentElement.setAttribute("data-theme", savedTheme);
    }
    syncThemeBtn();
    if (themeBtn) {
      themeBtn.addEventListener("click", () => {
        const next = document.documentElement.getAttribute("data-theme") === "light" ? "dark" : "light";
        document.documentElement.setAttribute("data-theme", next);
        writeStorage("op-theme", next);
        syncThemeBtn();
        announce(`Switched to ${next} theme.`, 0);
      });
    }

    // Collapsible mobile navigation menu
    const navToggle = $("navToggle");
    const navLinks = $("navLinks");
    const setNavOpen = (open) => {
      if (!navToggle || !navLinks) return;
      navLinks.classList.toggle("open", open);
      navToggle.setAttribute("aria-expanded", String(open));
      navToggle.textContent = open ? "Close" : "Menu";
    };
    if (navToggle && navLinks) {
      setNavOpen(false);
      navToggle.addEventListener("click", () => {
        setNavOpen(!navLinks.classList.contains("open"));
      });
      navLinks.addEventListener("click", (e) => {
        if (e.target.closest("a")) setNavOpen(false);
      });
      document.addEventListener("keydown", (e) => {
        if (e.key === "Escape" && navLinks.classList.contains("open")) {
          setNavOpen(false);
          navToggle.focus();
        }
      });
    }

    // Keep skip-link target visible cleanly below sticky nav
    const skip = document.querySelector(".skip-link");
    const main = $("main");
    const syncNavHeight = () => {
      const nav = document.querySelector(".topnav");
      if (!nav) return;
      const h = Math.ceil(nav.getBoundingClientRect().height);
      document.documentElement.style.setProperty("--nav-offset", `${h + 16}px`);
    };
    syncNavHeight();
    window.addEventListener("resize", syncNavHeight, { passive: true });

    if (skip && main) {
      if (!main.hasAttribute("tabindex")) main.setAttribute("tabindex", "-1");
      skip.addEventListener("click", (e) => {
        e.preventDefault();
        setNavOpen(false);
        syncNavHeight();
        const nav = document.querySelector(".topnav");
        const navBottom = nav ? nav.getBoundingClientRect().height : 0;
        const targetY = Math.max(0, main.getBoundingClientRect().top + window.scrollY - navBottom - 12);
        window.scrollTo({ top: targetY, behavior: "auto" });
        main.focus({ preventScroll: true });
      });
    }

    // Ensure keyboard focus never hides behind the sticky navigation bar
    document.addEventListener("focusin", (e) => {
      const el = e.target;
      if (!(el instanceof Element) || el.closest(".topnav") || el.classList.contains("skip-link")) return;
      const nav = document.querySelector(".topnav");
      if (!nav) return;
      const navBottom = nav.getBoundingClientRect().bottom;
      const rect = el.getBoundingClientRect();
      if (el.classList.contains("table-wrap") && rect.bottom > navBottom + 40) return;
      if (rect.height > 0 && rect.top < navBottom + 8) {
        window.scrollBy({ top: rect.top - navBottom - 16, behavior: "auto" });
      }
    });

    // Make horizontally scrollable tables keyboard-accessible (WCAG 2.1.1 / axe scrollable-region-focusable)
    document.querySelectorAll(".table-wrap").forEach((wrap, idx) => {
      if (!wrap.hasAttribute("tabindex")) wrap.setAttribute("tabindex", "0");
      if (!wrap.hasAttribute("role")) wrap.setAttribute("role", "region");
      if (!wrap.hasAttribute("aria-label")) wrap.setAttribute("aria-label", `Data table ${idx + 1}`);
    });
  };

  const setSelectIfValid = (el, val) => {
    if (!el || val === undefined || val === null) return false;
    const s = String(val);
    if ([...el.options].some((o) => o.value === s)) {
      el.value = s;
      return true;
    }
    return false;
  };
  const encodeConfigHash = (obj) => {
    const params = new URLSearchParams();
    for (const [k, v] of Object.entries(obj)) {
      if (v !== undefined && v !== null) params.set(k, String(v));
    }
    return "#cfg=" + params.toString();
  };

  const readConfigFromHash = () => {
    const h = window.location.hash || "";
    if (!h.startsWith("#cfg=")) return null;
    try {
      const params = new URLSearchParams(h.slice(5));
      const out = {};
      for (const [k, v] of params.entries()) out[k] = v;
      return Object.keys(out).length ? out : null;
    } catch (_) {
      return null;
    }
  };

  /* ---------- Compare A/B, Equations, JSON Export & Share URL ---------- */
  const createWorkbench = ({
    pageId,
    mountId,
    getState,
    applyState,
    getMetrics,
    getEquations,
    getSensitivity,
    onAfterApply,
  }) => {
    const mount = $(mountId);
    if (!mount) return { update() {}, freezeA() {}, clearA() {} };

    let frozenA = null;

    mount.innerHTML = `
      <div class="workbench-bar">
        <div class="wb-btn-group">
          <button type="button" class="wb-btn" data-wb="freeze" aria-pressed="false">Compare A/B: Freeze A</button>
          <button type="button" class="wb-btn" data-wb="clear" hidden>Clear A</button>
          <button type="button" class="wb-btn" data-wb="share">Copy link (#cfg)</button>
          <button type="button" class="wb-btn" data-wb="export">Export JSON</button>
        </div>
        <span class="wb-feedback" data-wb="feedback" role="status" aria-live="polite"></span>
      </div>
      <div class="compare-box" data-wb="compare" hidden></div>
      <div class="sensitivity-box" data-wb="sensitivity" hidden></div>
      <details class="math-drawer" data-wb="math">
        <summary>Show equations &amp; substituted numbers</summary>
        <div class="math-body" data-wb="mathBody"></div>
      </details>
    `;

    const freezeBtn = mount.querySelector('[data-wb="freeze"]');
    const clearBtn = mount.querySelector('[data-wb="clear"]');
    const shareBtn = mount.querySelector('[data-wb="share"]');
    const exportBtn = mount.querySelector('[data-wb="export"]');
    const feedbackEl = mount.querySelector('[data-wb="feedback"]');
    const compareEl = mount.querySelector('[data-wb="compare"]');
    const sensEl = mount.querySelector('[data-wb="sensitivity"]');
    const mathBody = mount.querySelector('[data-wb="mathBody"]');

    const setFeedback = (msg) => {
      if (!feedbackEl) return;
      feedbackEl.textContent = msg;
      window.setTimeout(() => {
        if (feedbackEl.textContent === msg) feedbackEl.textContent = "";
      }, 2800);
    };

    const renderCompare = () => {
      if (!frozenA) {
        compareEl.hidden = true;
        compareEl.innerHTML = "";
        freezeBtn.setAttribute("aria-pressed", "false");
        freezeBtn.textContent = "Compare A/B: Freeze A";
        clearBtn.hidden = true;
        return;
      }
      const curMetrics = getMetrics();
      freezeBtn.setAttribute("aria-pressed", "true");
      freezeBtn.textContent = "Update Frozen A";
      clearBtn.hidden = false;

      const rows = curMetrics
        .map((m) => {
          const prev = frozenA.metrics.find((x) => x.key === m.key);
          if (!prev) return "";
          const bothFinite = Number.isFinite(m.raw) && Number.isFinite(prev.raw);
          const diff = bothFinite ? m.raw - prev.raw : NaN;
          const pctStr = bothFinite ? fmtSignedPct(prev.raw, m.raw) : "";
          const diffCell = !bothFinite
            ? "—"
            : Math.abs(diff) < 1e-12
              ? "0 (0.0%)"
              : `${diff > 0 ? "+" : "−"}${m.fmtDelta ? m.fmtDelta(Math.abs(diff)) : Math.abs(diff).toFixed(2)} (${pctStr})`;
          const cls = !bothFinite || Math.abs(diff) < 1e-12
            ? "delta-zero"
            : (m.lowerIsBetter ? diff < 0 : diff > 0)
              ? "delta-good"
              : "delta-warn";
          return `<tr>
            <td>${esc(m.label)}</td>
            <td class="mono">${esc(prev.display)}</td>
            <td class="mono">${esc(m.display)}</td>
            <td class="mono ${cls}">${esc(diffCell)}</td>
          </tr>`;
        })
        .join("");

      compareEl.innerHTML = `
        <div class="compare-head">
          <strong>Compare A/B</strong>
          <span>A: ${esc(frozenA.label)} → B: Current configuration</span>
        </div>
        <div class="table-wrap" tabindex="0" role="region" aria-label="Compare A/B table" style="margin:0.5rem 0 0;">
          <table>
            <thead>
              <tr><th scope="col">Metric</th><th scope="col">Frozen A</th><th scope="col">Current B</th><th scope="col">Difference (B − A)</th></tr>
            </thead>
            <tbody>${rows}</tbody>
          </table>
        </div>
      `;
      compareEl.hidden = false;
    };

    const renderMathAndSensitivity = () => {
      if (typeof getSensitivity === "function") {
        const sens = getSensitivity();
        if (sens && sens.items && sens.items.length) {
          sensEl.innerHTML = `
            <div class="sens-head">
              <strong>${esc(sens.title || "Sensitivity range")}</strong>
              <span class="ev-badge ev-modeled">modeled</span>
            </div>
            <div class="sens-grid">
              ${sens.items
                .map(
                  (it) =>
                    `<div class="sens-item"><span class="sens-k">${esc(it.label)}</span><strong class="mono">${esc(it.value)}</strong><span class="sens-sub">${esc(it.note || "")}</span></div>`,
                )
                .join("")}
            </div>
          `;
          sensEl.hidden = false;
        } else {
          sensEl.hidden = true;
        }
      }

      if (typeof getEquations === "function") {
        const eqs = getEquations() || [];
        mathBody.innerHTML = eqs
          .map(
            (eq) => `
            <div class="eq-item">
              <div class="eq-head">
                <strong>${esc(eq.title)}</strong>
                ${eq.evidence ? `<span class="ev-badge ev-${esc(eq.evidence)}">${esc(eq.evidence)}</span>` : ""}
              </div>
              <div class="eq-formula"><code>${esc(eq.formula)}</code></div>
              <div class="eq-sub">${esc(eq.substituted)}</div>
            </div>`,
          )
          .join("");
      }
    };

    const freezeA = (label = "Baseline") => {
      frozenA = {
        label,
        state: getState(),
        metrics: getMetrics(),
      };
      renderCompare();
      announce(`Frozen configuration A (${label}) for A/B comparison.`, 0);
    };

    const clearA = () => {
      frozenA = null;
      renderCompare();
      announce("Cleared A/B comparison.", 0);
    };

    freezeBtn.addEventListener("click", () => freezeA("Snapshot A"));
    clearBtn.addEventListener("click", clearA);

    shareBtn.addEventListener("click", async () => {
      const hash = encodeConfigHash(getState());
      try {
        window.history.replaceState(null, "", hash);
      } catch (_) {
        window.location.hash = hash;
      }
      const fullUrl = window.location.href;
      try {
        if (navigator.clipboard && navigator.clipboard.writeText) {
          await navigator.clipboard.writeText(fullUrl);
          setFeedback("Copied shareable #cfg URL.");
        } else {
          throw new Error("no clipboard");
        }
      } catch (_) {
        setFeedback("Updated URL fragment (#cfg=...) in address bar.");
      }
    });

    exportBtn.addEventListener("click", () => {
      const payload = {
        guide: pageId,
        config: getState(),
        metrics: getMetrics().map(({ key, label, display, raw }) => ({ key, label, display, raw })),
        equations: typeof getEquations === "function" ? getEquations() : [],
        url_fragment: encodeConfigHash(getState()),
        exported_at: new Date().toISOString(),
      };
      const blob = new Blob([JSON.stringify(payload, null, 2) + "\n"], { type: "application/json" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `open-pretrain-${pageId}-config.json`;
      document.body.appendChild(a);
      a.click();
      document.body.removeChild(a);
      window.setTimeout(() => URL.revokeObjectURL(url), 500);
      setFeedback("Exported configuration JSON.");
    });

    // Hydrate from #cfg= URL fragment on load
    const initialCfg = readConfigFromHash();
    if (initialCfg && typeof applyState === "function") {
      applyState(initialCfg);
      if (typeof onAfterApply === "function") onAfterApply();
    }

    return {
      update() {
        renderCompare();
        renderMathAndSensitivity();
      },
      freezeA,
      clearA,
      getFrozenA() {
        return frozenA;
      },
      getExportPayload() {
        return {
          guide: pageId,
          config: getState(),
          metrics: getMetrics().map(({ key, label, display, raw }) => ({ key, label, display, raw })),
          url_fragment: encodeConfigHash(getState()),
        };
      },
    };
  };

  /* ---------- Guided Experiment ("Try this experiment") ---------- */
  const createExperiment = ({
    mountId,
    title,
    prompt,
    choices,
    correctIndex,
    explanation,
    baselineLabel,
    runLabel,
    applyBaseline,
    applyExperiment,
    workbench,
  }) => {
    const mount = $(mountId);
    if (!mount) return;

    mount.innerHTML = `
      <section class="exp-card" aria-labelledby="${esc(mountId)}-title">
        <div class="exp-head">
          <span class="ev-badge ev-derived">Try this experiment</span>
          <h3 id="${esc(mountId)}-title">${esc(title)}</h3>
        </div>
        <p class="exp-prompt">${esc(prompt)}</p>
        <div class="exp-choices" role="group" aria-label="Predict the outcome">
          ${choices
            .map(
              (c, idx) =>
                `<button type="button" class="exp-choice" data-exp-choice="${idx}" aria-pressed="false">${esc(c)}</button>`,
            )
            .join("")}
        </div>
        <div class="exp-actions">
          <button type="button" class="wb-btn primary" data-exp-run>${esc(runLabel || "Run experiment & compare A/B")}</button>
          <button type="button" class="wb-btn" data-exp-reset>Reset baseline</button>
        </div>
        <p class="exp-reveal" data-exp-reveal role="status" aria-live="polite" hidden></p>
      </section>
    `;

    const choiceBtns = [...mount.querySelectorAll("[data-exp-choice]")];
    const runBtn = mount.querySelector("[data-exp-run]");
    const resetBtn = mount.querySelector("[data-exp-reset]");
    const revealEl = mount.querySelector("[data-exp-reveal]");

    const showReveal = (prefix) => {
      revealEl.textContent = `${prefix}${explanation}`;
      revealEl.hidden = false;
    };

    choiceBtns.forEach((btn, idx) => {
      btn.addEventListener("click", () => {
        choiceBtns.forEach((b, k) => {
          b.setAttribute("aria-pressed", String(k === idx));
          b.classList.toggle("is-correct", k === correctIndex);
          b.classList.toggle("is-wrong", k === idx && k !== correctIndex);
        });
        const prefix =
          idx === correctIndex
            ? "Spot on. "
            : `Not quite — expected: "${choices[correctIndex]}". `;
        showReveal(prefix);
      });
    });

    runBtn.addEventListener("click", () => {
      if (typeof applyBaseline === "function") applyBaseline();
      if (workbench) workbench.freezeA(baselineLabel || "Experiment Baseline");
      if (typeof applyExperiment === "function") applyExperiment();
      if (revealEl.hidden) {
        showReveal("Observed in Compare A/B above: ");
      }
      announce(`Experiment applied: ${title}`, 0);
    });

    resetBtn.addEventListener("click", () => {
      if (typeof applyBaseline === "function") applyBaseline();
      if (workbench) workbench.clearA();
      announce("Reset experiment baseline.", 0);
    });
  };

  window.OP = {
    $,
    esc,
    readStorage,
    writeStorage,
    fmtMoney,
    fmtParams,
    fmtTokens,
    fmtSci,
    fmtSciPlain,
    fmtDuration,
    fmtGb,
    fmtSignedPct,
    announce,
    initChrome,
    setSelectIfValid,
    encodeConfigHash,
    readConfigFromHash,
    createWorkbench,
    createExperiment,
  };
})();
