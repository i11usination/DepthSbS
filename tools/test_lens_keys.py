"""Typing lens: what may open it. No window, no real keys read:
1. only typed characters open it; space / Enter / arrows / Home / End / Backspace / Delete alone don't;
2. those keys keep an open lens open; shortcuts with Ctrl or Win never count;
3. the focused-element fallback only takes text boxes (play buttons, links: never)."""
import os
import sys
import types

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from depthsbs import typing_lens as T  # noqa: E402

FAILS = []


def check(name, ok, info=""):
    print("%s %s %s" % ("PASS" if ok else "FAIL", name, "" if ok else info))
    if not ok:
        FAILS.append(name)


down = set()
asked = [0]
tick = [1000]                # Windows' "time of the last input": moves with every key down or up


def key_state(vk):
    asked[0] += 1
    return 0x8000 if vk in down else 0


T.user32 = types.SimpleNamespace(GetAsyncKeyState=key_state)
T.winapi = types.SimpleNamespace(last_input_tick=lambda: tick[0])
T.kernel32 = types.SimpleNamespace(GetTickCount=lambda: tick[0] + 200)
tw = T.TypingWatcher(hold_s=1.5)


def press(keys):
    tick[0] += set(keys) != down
    down.clear()
    down.update(keys)
    return tw._typed()


for name, vk in (("space", 0x20), ("Enter", 0x0D), ("left arrow", 0x25), ("Home", 0x24), ("End", 0x23),
                 ("Backspace", 0x08), ("Delete", 0x2E)):
    check("%s alone: does not open the lens" % name, press({vk}) == 1)
for name, vk in (("letter K", 0x4B), ("digit 5", 0x35), ("comma", 0xBC), ("numpad 3", 0x63)):
    check("%s: opens the lens" % name, press({vk}) == 2)
check("Ctrl+C: not typing", press({0x43, 0x11}) == 0)
check("Win+S: not typing", press({0x53, 0x5B}) == 0)
check("no key: nothing", press(set()) == 0)
asked[0] = 0                 # without any new input the 75 keys are not asked again ...
check("no new input: nothing, and no key is asked", press(set()) == 0 and asked[0] == 0, asked[0])
check("a key held down is seen on every look", press({0x41}) == 2 and press({0x41}) == 2 and press({0x41}) == 2)
check("let go: nothing", press(set()) == 0)
T.kernel32.GetTickCount = lambda: tick[0] + 30      # ... unless that input is only just over
tw._quiet = None
press(set())
asked[0] = 0
check("input a moment ago: the keys are asked again", press(set()) == 0 and asked[0] >= 70, asked[0])
T.kernel32.GetTickCount = lambda: tick[0] + 200


def step(now, keys):         # the watcher loop's rule, without its thread
    k = press(keys)
    if k == 2 or (k == 1 and now - tw.typed_at < tw.hold_s):
        tw.typed_at = now
    return now - tw.typed_at < tw.hold_s


tw.typed_at = -1e9
check("space on a video: lens stays shut", not step(10.0, {0x20}) and not step(10.5, {0x20}))
check("typing a letter: lens opens", step(20.0, {0x41}))
check("then space and arrows keep it open", step(21.0, {0x20}) and step(22.0, {0x25}) and step(23.4, {0x08}))
check("then 2 s of nothing: shut", not step(25.0, set()))
check("then space alone: stays shut", not step(26.0, {0x20}))

# 3. focus fallback: only text boxes (layout.ElementScanner)
src = open(os.path.join(ROOT, "depthsbs", "layout.py"), encoding="utf-8").read()
w = open(os.path.join(ROOT, "depthsbs", "workers.py"), encoding="utf-8").read()
check("scanner keeps a text-box-only focus", 'ControlTypeName in ("EditControl", "ComboBoxControl")' in src)
check("only the text box focus reaches the lens", "focus = sc.focus_text" in w and "focus = sc.focus\n" not in w)

print("ALL PASS" if not FAILS else "FAILED: %s" % FAILS)
sys.exit(1 if FAILS else 0)
