"""Offline file:// browser regression, accessibility (axe-core), and math invariant tests."""

from math import isclose
import os
from pathlib import Path
import re
import unittest

try:
    from playwright.sync_api import sync_playwright
except ImportError:  # pragma: no cover - optional dev dependency
    sync_playwright = None

try:
    from axe_playwright_python.sync_playwright import Axe
except ImportError:  # pragma: no cover - optional dev dependency
    Axe = None

ROOT = Path(__file__).resolve().parents[1]
WEBSITE_DIR = ROOT / "website"
OFFLINE_PAGES = (
    "index.html",
    "optimizers.html",
    "tokenizers.html",
    "attention-and-kernels.html",
    "post-training-and-personal-llms.html",
)
REQUIRE_BROWSER = (
    os.environ.get("REQUIRE_BROWSER_TESTS") == "1"
    or os.environ.get("CI", "").lower() == "true"
)


def _page_uri(name: str, fragment: str = "") -> str:
    return (WEBSITE_DIR / name).resolve().as_uri() + fragment


def _launch_chromium(pw):
    """Prefer Playwright-managed Chromium (used in CI), falling back to local Chrome."""
    try:
        return pw.chromium.launch(headless=True)
    except Exception:
        return pw.chromium.launch(channel="chrome", headless=True)


class OfflineWebsiteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if sync_playwright is None:
            if REQUIRE_BROWSER:
                raise RuntimeError(
                    "Playwright is required when CI=true or REQUIRE_BROWSER_TESTS=1"
                )
            raise unittest.SkipTest("playwright is required for browser tests")
        cls.pw = sync_playwright().start()
        cls.browser = _launch_chromium(cls.pw)

    @classmethod
    def tearDownClass(cls):
        cls.browser.close()
        cls.pw.stop()

    def _new_offline_page(self, *, width=1280, height=900, block_storage=False):
        context = self.browser.new_context(viewport={"width": width, "height": height})
        # Enforce true offline mode: block every non-file:// network request.
        context.route(
            "**/*",
            lambda route: route.continue_()
            if route.request.url.startswith("file://")
            else route.abort(),
        )
        if block_storage:
            context.add_init_script(
                """
                const deny = () => { throw new DOMException('Storage blocked', 'SecurityError'); };
                Object.defineProperty(window, 'localStorage', { get: deny, configurable: true });
                Object.defineProperty(window, 'sessionStorage', { get: deny, configurable: true });
                """
            )
        page = context.new_page()
        errors = []
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        return context, page, errors

    def test_calculator_edge_cases_and_8b_personalization(self):
        context, page, errors = self._new_offline_page()
        try:
            # 1. Tokenizer default is exact 128,000 (not 128,256) and 65,536 / 65,537 work
            page.goto(_page_uri("tokenizers.html"))
            self.assertEqual(page.locator("#tokV").input_value(), "128000")
            self.assertEqual(page.locator("#tokVNum").input_value(), "128000")
            self.assertEqual(page.inner_text("#tokVVal").strip(), "128,000")

            page.click('button[data-vocab="65536"]')
            self.assertEqual(page.inner_text("#tokVVal").strip(), "65,536")
            self.assertIn("uint16", page.inner_text("#tDiskNote"))
            disk_16 = float(page.inner_text("#tDiskSize").split()[0])

            page.click('button[data-vocab="65537"]')
            self.assertEqual(page.inner_text("#tokVVal").strip(), "65,537")
            self.assertIn("uint32", page.inner_text("#tDiskNote"))
            disk_32 = float(page.inner_text("#tDiskSize").split()[0])
            self.assertTrue(isclose(disk_32, disk_16 * 2.0, rel_tol=0.05), (disk_16, disk_32))

            # Exact numeric input works for arbitrary integer values
            page.fill("#tokVNum", "50257")
            self.assertEqual(page.inner_text("#tokVVal").strip(), "50,257")
            self.assertIn("uint16", page.inner_text("#tDiskNote"))

            # 2. Pretraining: 1e3 GPUs -> 1,000 (not 1), Custom preset state, Llama 3 8B 1-GPU OOM alert
            page.goto(_page_uri("index.html"))
            self.assertEqual(page.get_attribute('button[data-preset="nano"]', "aria-pressed"), "true")

            page.fill("#numGpus", "1e3")
            self.assertEqual(page.inner_text("#numGpusVal").strip(), "1,000")
            self.assertEqual(page.get_attribute('button[data-preset="nano"]', "aria-pressed"), "false")
            self.assertEqual(page.get_attribute('button[data-preset="custom"]', "aria-pressed"), "true")

            page.click('button[data-preset="llama3_8b"]')
            self.assertEqual(page.get_attribute('button[data-preset="llama3_8b"]', "aria-pressed"), "true")
            page.fill("#numGpus", "1")
            self.assertEqual(page.get_attribute('button[data-preset="custom"]', "aria-pressed"), "true")
            warn = page.locator("#vramWarning")
            self.assertTrue(warn.is_visible())
            warn_text = warn.inner_text()
            self.assertIn("128.0 GB", warn_text)
            self.assertIn("80 GB", warn_text)
            self.assertEqual(page.inner_text("#outWall").strip(), "Infeasible (OOM)")

            # 3. Post-training: 8B personalization default ($0.92, 84 MB) decoupled from rlModel
            page.goto(_page_uri("post-training-and-personal-llms.html"))
            self.assertEqual(page.locator("#rlModel").input_value(), "32")
            self.assertEqual(page.locator("#personalModel").input_value(), "8")
            self.assertEqual(page.inner_text("#pCost").strip(), "$0.92")
            self.assertIn("84 MB", page.inner_text("#pDisk"))
            self.assertIn("0.37 H100-hr", page.inner_text("#pDisk"))

            rl_cost_32 = page.inner_text("#rlCost").strip()
            page.select_option("#rlModel", "70")
            self.assertNotEqual(page.inner_text("#rlCost").strip(), rl_cost_32)
            self.assertEqual(page.inner_text("#pCost").strip(), "$0.92")
            self.assertIn("84 MB", page.inner_text("#pDisk"))

            page.select_option("#personalModel", "32")
            self.assertEqual(page.inner_text("#pCost").strip(), "$3.68")
            self.assertIn("336 MB", page.inner_text("#pDisk"))
            self.assertEqual(errors, [])
        finally:
            context.close()

    def test_mathematical_invariants(self):
        context, page, errors = self._new_offline_page()
        try:
            # 1. Pretraining: doubling GPUs halves wall time while keeping GPU-hours & cost constant
            page.goto(_page_uri("index.html"))
            page.click('button[data-preset="chinchilla1b"]')
            cost_8 = page.inner_text("#outCost").strip()
            hrs_8 = page.inner_text("#outGpuHours").strip()
            wall_8 = float(page.inner_text("#outWall").split()[0])
            page.fill("#numGpus", "16")
            cost_16 = page.inner_text("#outCost").strip()
            hrs_16 = page.inner_text("#outGpuHours").strip()
            wall_16 = float(page.inner_text("#outWall").split()[0])
            self.assertEqual(cost_8, cost_16)
            self.assertEqual(hrs_8, hrs_16)
            self.assertTrue(isclose(wall_16, wall_8 / 2.0, rel_tol=0.03), (wall_8, wall_16))

            # 2. Optimizers: Muon/AdamW static memory ratio is exactly 12/16 (0.75)
            page.goto(_page_uri("optimizers.html"))
            adam_gb = float(page.inner_text("#cAdamVram").split()[0])
            muon_gb = float(page.inner_text("#cMuonVram").split()[0])
            self.assertTrue(isclose(muon_gb / adam_gb, 0.75, rel_tol=0.01), (muon_gb, adam_gb))

            # 3. Tokenizers: 65,536 -> 65,537 keeps token count identical and doubles disk size
            page.goto(_page_uri("tokenizers.html"))
            page.click('button[data-vocab="65536"]')
            tok_a = page.inner_text("#tCorpusTok").strip()
            disk_a = float(page.inner_text("#tDiskSize").split()[0])
            page.click('button[data-vocab="65537"]')
            tok_b = page.inner_text("#tCorpusTok").strip()
            disk_b = float(page.inner_text("#tDiskSize").split()[0])
            self.assertEqual(tok_a, tok_b)
            self.assertTrue(isclose(disk_b, disk_a * 2.0, rel_tol=0.05), (disk_a, disk_b))

            # 4. Attention: doubling S (32K -> 64K) doubles MHA/GQA/MLA while 5:1 Hybrid grows < 2x
            page.goto(_page_uri("attention-and-kernels.html"))
            page.locator("#kvSeq").fill("15")  # 32K
            mha_32 = float(page.inner_text("#kvMha").split()[0])
            gqa_32 = float(page.inner_text("#kvGqa").split()[0])
            mla_32 = float(page.inner_text("#kvMla").split()[0])
            hyb_32 = float(page.inner_text("#kvHyb").split()[0])
            page.locator("#kvSeq").fill("16")  # 64K
            mha_64 = float(page.inner_text("#kvMha").split()[0])
            gqa_64 = float(page.inner_text("#kvGqa").split()[0])
            mla_64 = float(page.inner_text("#kvMla").split()[0])
            hyb_64 = float(page.inner_text("#kvHyb").split()[0])
            self.assertTrue(isclose(mha_64, mha_32 * 2.0, rel_tol=0.02))
            self.assertTrue(isclose(gqa_64, gqa_32 * 2.0, rel_tol=0.02))
            self.assertTrue(isclose(mla_64, mla_32 * 2.0, rel_tol=0.02))
            self.assertLess(hyb_64 / hyb_32, 1.95)

            # 5. Post-training: doubling G (16 -> 32) doubles rollout tokens & RLVR cost, preserves 8B personal
            page.goto(_page_uri("post-training-and-personal-llms.html"))
            tok_16 = float(page.inner_text("#rlTokTotal").split()[0])
            cost_16 = float(re.sub(r"[^0-9.]", "", page.inner_text("#rlCost")))
            page.locator("#rlGroup").fill("32")
            tok_32 = float(page.inner_text("#rlTokTotal").split()[0])
            cost_32 = float(re.sub(r"[^0-9.]", "", page.inner_text("#rlCost")))
            self.assertTrue(isclose(tok_32, tok_16 * 2.0, rel_tol=0.02))
            self.assertTrue(isclose(cost_32, cost_16 * 2.0, rel_tol=0.02))
            self.assertEqual(page.inner_text("#pCost").strip(), "$0.92")
            self.assertEqual(errors, [])
        finally:
            context.close()

    def test_compare_ab_experiments_equations_and_url_fragment_roundtrip(self):
        context, page, errors = self._new_offline_page()
        try:
            for name in OFFLINE_PAGES:
                with self.subTest(page=name):
                    page.goto(_page_uri(name))
                    # Prediction + Run experiment triggers Compare A/B table
                    page.locator("[data-exp-choice]").first.click()
                    self.assertTrue(page.locator("[data-exp-reveal]").is_visible())
                    page.locator("[data-exp-run]").click()
                    compare_box = page.locator('[data-wb="compare"]')
                    self.assertTrue(compare_box.is_visible())
                    self.assertGreaterEqual(compare_box.locator("tbody tr").count(), 3)

                    # Equation drawer opens and shows substituted math
                    math_drawer = page.locator('[data-wb="math"]')
                    math_drawer.locator("summary").click()
                    self.assertGreaterEqual(math_drawer.locator(".eq-item").count(), 2)

                    # Sensitivity range visible
                    self.assertTrue(page.locator('[data-wb="sensitivity"]').is_visible())

                    # Share link encodes #cfg=... fragment and restores state on reload
                    page.locator('[data-wb="share"]').click()
                    frag = page.evaluate("window.location.hash")
                    self.assertTrue(frag.startswith("#cfg="), (name, frag))
                    before_snapshot = page.evaluate(
                        "document.querySelector('[data-wb=\"compare\"] tbody tr td:nth-child(3)').textContent"
                    )
                    fresh = context.new_page()
                    fresh.goto(_page_uri(name, frag))
                    fresh.locator('[data-wb="freeze"]').click()
                    after_snapshot = fresh.evaluate(
                        "document.querySelector('[data-wb=\"compare\"] tbody tr td:nth-child(2)').textContent"
                    )
                    self.assertEqual(before_snapshot, after_snapshot)
                    fresh.close()

                    # Clear A/B comparison works cleanly
                    page.locator('[data-wb="clear"]').click()
                    self.assertTrue(compare_box.is_hidden())
            self.assertEqual(errors, [])
        finally:
            context.close()

    def test_mobile_nav_skip_link_keyboard_sort_valuetext_and_axe_core(self):
        context, page, errors = self._new_offline_page(width=390, height=844)
        try:
            for name in OFFLINE_PAGES:
                with self.subTest(page=name):
                    page.goto(_page_uri(name))
                    # Mobile sticky nav is compact (< 80px) when collapsed
                    nav_h = page.locator(".topnav").evaluate("el => el.getBoundingClientRect().height")
                    self.assertLess(nav_h, 80, (name, nav_h))
                    self.assertTrue(page.locator("#navToggle").is_visible())
                    self.assertFalse(page.locator("#navLinks").is_visible())

                    # Mobile menu opens and closes via Escape
                    page.click("#navToggle")
                    self.assertEqual(page.get_attribute("#navToggle", "aria-expanded"), "true")
                    self.assertTrue(page.locator("#navLinks").is_visible())
                    page.keyboard.press("Escape")
                    self.assertEqual(page.get_attribute("#navToggle", "aria-expanded"), "false")

                    # Skip link moves focus to #main, and first focused content link sits BELOW sticky nav
                    page.locator(".skip-link").focus()
                    page.keyboard.press("Enter")
                    self.assertEqual(page.evaluate("document.activeElement.id"), "main")
                    page.keyboard.press("Tab")
                    nav_bottom = page.locator(".topnav").evaluate("el => el.getBoundingClientRect().bottom")
                    focused_top = page.evaluate("document.activeElement.getBoundingClientRect().top")
                    self.assertGreaterEqual(
                        focused_top,
                        nav_bottom,
                        f"{name}: first focused link obscured behind sticky nav ({focused_top} < {nav_bottom})",
                    )

                    # Zero horizontal overflow at 390px
                    self.assertTrue(
                        page.evaluate("document.documentElement.scrollWidth <= innerWidth"),
                        (name, 390),
                    )

                    # Persistent underline on inline links
                    underline = page.evaluate(
                        """() => {
                            const link = document.querySelector('main p a, main .callout a');
                            return link ? getComputedStyle(link).textDecorationLine : '';
                        }"""
                    )
                    self.assertIn("underline", underline)

                    # Automated axe-core checks in both dark and light themes
                    if Axe is not None:
                        axe = Axe()
                        for theme in ("dark", "light"):
                            page.evaluate(
                                "(t) => document.documentElement.setAttribute('data-theme', t)",
                                theme,
                            )
                            res = axe.run(page)
                            violations = res.response.get("violations", [])
                            self.assertEqual(
                                violations,
                                [],
                                f"axe-core violations on {name} ({theme}): "
                                + ", ".join(f"{v['id']} ({len(v['nodes'])})" for v in violations),
                            )

            # Desktop keyboard sorting, logarithmic aria-valuetext, debounced announcement, light contrast
            page.set_viewport_size({"width": 1280, "height": 900})
            page.goto(_page_uri("index.html"))
            self.assertIn("124 M", page.get_attribute("#activeParams", "aria-valuetext"))
            self.assertIn("2.5 B", page.get_attribute("#tokensT", "aria-valuetext"))
            page.click('button[data-preset="llama3_8b"]')
            page.wait_for_timeout(420)
            self.assertIn("FLOPs", page.inner_text("#srAnnounce"))

            tokens_btn = page.locator("#runsTable th[data-sort='tokens'] .sort-btn")
            tokens_btn.focus()
            page.keyboard.press("Enter")
            self.assertEqual(page.get_attribute("#runsTable th[data-sort='tokens']", "aria-sort"), "descending")
            self.assertIn("Qwen3", page.locator("#runsBody tr").first.inner_text())
            page.keyboard.press("Space")
            self.assertEqual(page.get_attribute("#runsTable th[data-sort='tokens']", "aria-sort"), "ascending")
            self.assertIn("Chinchilla 70B", page.locator("#runsBody tr").first.inner_text())

            page.goto(_page_uri("optimizers.html"))
            self.assertIn("parameters", page.get_attribute("#optParams", "aria-valuetext"))
            self.assertIn("1.00 T", page.get_attribute("#optTokens", "aria-valuetext"))
            self.assertIn("4.0 M", page.get_attribute("#optBatch", "aria-valuetext"))

            page.goto(_page_uri("attention-and-kernels.html"))
            self.assertIn("128 K", page.get_attribute("#kvSeq", "aria-valuetext"))
            page.locator("#kvSeq").fill("20")
            self.assertIn("1 M", page.get_attribute("#kvSeq", "aria-valuetext"))

            # Light-theme WCAG AA contrast check
            page.goto(_page_uri("post-training-and-personal-llms.html"))
            page.click("#themeToggle")
            ratios = page.evaluate(
                """() => {
                    const cs = getComputedStyle(document.documentElement);
                    const parseHex = (h) => {
                        const s = h.trim().replace('#', '');
                        return [0, 2, 4].map((i) => parseInt(s.slice(i, i + 2), 16) / 255);
                    };
                    const lum = (rgb) => {
                        const [r, g, b] = rgb.map((c) => (c <= 0.03928 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4));
                        return 0.2126 * r + 0.7152 * g + 0.0722 * b;
                    };
                    const contrast = (fg, bg) => {
                        const l1 = lum(parseHex(fg)), l2 = lum(parseHex(bg));
                        return (Math.max(l1, l2) + 0.05) / (Math.min(l1, l2) + 0.05);
                    };
                    const bgs = { surface: cs.getPropertyValue('--surface'), surface2: cs.getPropertyValue('--surface-2') };
                    const fgs = ['--text', '--muted', '--accent', '--accent-2', '--warn', '--danger', '--purple'];
                    const out = {};
                    for (const fg of fgs) {
                        const val = cs.getPropertyValue(fg);
                        out[fg] = { surface: contrast(val, bgs.surface), surface2: contrast(val, bgs.surface2) };
                    }
                    return out;
                }"""
            )
            for token, vals in ratios.items():
                for bg_name, ratio in vals.items():
                    self.assertGreaterEqual(ratio, 4.5, f"{token} on {bg_name} contrast {ratio:.2f} < 4.5")
            self.assertEqual(errors, [])
        finally:
            context.close()

    def test_blocked_local_storage_resilience(self):
        context, page, errors = self._new_offline_page(block_storage=True)
        try:
            for name in OFFLINE_PAGES:
                with self.subTest(page=name):
                    page.goto(_page_uri(name))
                    page.click("#themeToggle")
                    self.assertEqual(
                        page.evaluate("document.documentElement.getAttribute('data-theme')"),
                        "light",
                    )
                    page.locator('[data-wb="freeze"]').click()
                    self.assertTrue(page.locator('[data-wb="compare"]').is_visible())
            self.assertEqual(page.inner_text("#pCost").strip(), "$0.92")
            self.assertIn("84 MB", page.inner_text("#pDisk"))
            self.assertEqual(errors, [])
        finally:
            context.close()


if __name__ == "__main__":
    unittest.main()
