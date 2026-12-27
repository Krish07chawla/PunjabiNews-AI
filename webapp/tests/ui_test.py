"""Browser test of the website. Needs: pip install playwright (and Chrome).
Usage: python webapp/tests/ui_test.py [url]     (default: starts a local server)"""
import functools, http.server, os, sys, threading
from playwright.sync_api import sync_playwright
here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
if len(sys.argv) > 1: url = sys.argv[1]
else:
    class Quiet(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *a): pass
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Quiet, directory=here)); threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_port}/index.html"
results = []
def check(name, ok): results.append(ok); print("PASS" if ok else "FAIL", name)
with sync_playwright() as p:
    try: b = p.chromium.launch(channel="chrome", args=["--no-sandbox"])
    except Exception: b = p.chromium.launch(args=["--no-sandbox"])
    pg = b.new_page(viewport={"width": 1280, "height": 900}); errors = []
    pg.on("pageerror", lambda e: errors.append(str(e)))
    pg.goto(url); pg.wait_for_selector(".verdict", timeout=60000); check("page loads and classifies the first example", True)
    right = 0
    for i in range(6):          # the seventh example mixes two topics
        c = pg.locator("#examples button").nth(i); c.click(); pg.wait_for_timeout(400); right += c.inner_text() in pg.inner_text("#verdict p")
    print("     examples answered with their newspaper section:", right, "of 6")
    old = pg.inner_text("#verdict p"); pg.fill("#text", "ਭਾਰਤੀ ਕ੍ਰਿਕਟ ਟੀਮ ਨੇ ਮੈਚ ਜਿੱਤ ਕੇ ਵਿਸ਼ਵ ਕੱਪ ਦੇ ਫਾਈਨਲ ਵਿਚ ਥਾਂ ਬਣਾਈ"); pg.wait_for_timeout(600); check("typed cricket headline is Sports", "Sports" in pg.inner_text("#verdict p"))
    pg.fill("#text", "ਕਿਸਾਨਾਂ ਦੀ ਮਹਾਪੰਚਾਇਤ ਵਿਚ ਸਰਕਾਰ ਖ਼ਿਲਾਫ਼ ਐਲਾਨ, ਸਕੂਲ ਬੰਦ ਰੱਖਣ ਦੀ ਮੰਗ"); seen = set()     # touches several sections
    for v in pg.eval_on_selector_all("#model option", "o => o.map(x => x.value)"):
        pg.select_option("#model", v); pg.wait_for_timeout(500); t = pg.inner_text("#verdict p"); seen.add(t); s = sum(float(x.replace("%", "")) for x in pg.locator(".thread b").all_inner_texts())
        check(f"model {v}: answers '{t}', scores add up to 100%", 99 < s < 101)
    check("different models give different confidence", len(seen) > 4)
    pg.wait_for_function("document.querySelectorAll('#compare .line').length === 7", timeout=60000); check("comparison lists 7 models", pg.locator("#compare .line").count() == 7)
    pg.click("#rf"); pg.wait_for_function("document.querySelectorAll('#compare .line').length === 8", timeout=60000); check("Random Forest can be added", True)
    pg.click("#modeSeg button:nth-child(2)"); pg.locator("#examples button", has_text="Mixed topic").click(); pg.wait_for_function("document.querySelectorAll('.verdict span').length === 2", timeout=60000)
    line = pg.inner_text("#verdict p"); check(f"several topics: '{line}'", "Sports" in line and "Politics" in line)
    pg.locator("#examples button", has_text="Education").click(); pg.wait_for_timeout(500); check("several topics: a clear headline keeps one topic", pg.locator(".verdict span").count() == 1); pg.click("#modeSeg button:nth-child(1)")
    bars = pg.locator("#agree .line span").all_inner_texts(); pg.click("#cmpSeg button:nth-child(2)"); cells = [r.split("\t") for r in pg.locator("#agree tr").all_inner_texts()[1:]]
    check("score table: 8 models x 6 sections, same answers as the bars", len(cells) == 8 and all(len(c) == 8 for c in cells) and bars == [f"{c[0]}: {c[1]}" for c in cells])
    check("score table: every row adds up to 100%", all(99 < sum(float(x.strip("%")) for x in c[2:]) < 101 for c in cells))
    pg.click("#cmpSeg button:nth-child(3)"); check("accuracy table lists 14 models", pg.locator("#facts tr").count() == 15 and "BERT" in pg.inner_text("#facts tr:nth-child(2)"))
    pg.click("#facts th:nth-child(6) button"); check("accuracy table can be sorted by training time", "BERT" in pg.inner_text("#facts tr:last-child")); pg.click("#cmpSeg button:nth-child(1)")
    pg.click("#clear"); pg.wait_for_timeout(300); check("empty text shows guidance", "Paste a headline" in pg.inner_text("#verdict"))
    pg.fill("#text", "<img src=x onerror=alert(1)> 12345"); pg.wait_for_timeout(500); check("unknown or unsafe text is handled", pg.locator("#verdict img").count() == 0)
    pg.fill("#text", "यह हिंदी में लिखी एक खबर है"); pg.wait_for_timeout(500); check("Hindi text is refused with a reason", "Gurmukhi" in pg.inner_text("#verdict"))
    for m in ["train_loss", "val_acc"]: pg.locator("#curveSeg button", has_text="Training loss" if m == "train_loss" else "accuracy").click()
    check("optimizer chart redraws", pg.locator("#curves polyline").count() == 6)
    pg.select_option("#cmModel", index=0); check("confusion matrix has 36 cells", pg.locator(".cm div[title]").count() == 36)
    for w in [360, 768, 1280]:
        pg.set_viewport_size({"width": w, "height": 800}); pg.wait_for_timeout(200); check(f"no sideways scrolling at {w}px", pg.evaluate("document.documentElement.scrollWidth <= innerWidth"))
    check("no script errors " + "; ".join(errors), not errors); b.close()
print(f"{sum(results)} of {len(results)} checks passed"); sys.exit(0 if all(results) else 1)
