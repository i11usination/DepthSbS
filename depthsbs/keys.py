"""Shortcut text <-> Windows hotkey codes, e.g. "Ctrl+Alt+X" <-> (MOD_CONTROL | MOD_ALT, ord("X"))."""
MOD_ALT, MOD_CONTROL, MOD_SHIFT, MOD_WIN = 0x1, 0x2, 0x4, 0x8
MODS = (("Ctrl", MOD_CONTROL), ("Alt", MOD_ALT), ("Shift", MOD_SHIFT), ("Win", MOD_WIN))
NAMED = {"Pause": 0x13, "PgUp": 0x21, "PgDn": 0x22, "End": 0x23, "Home": 0x24, "Insert": 0x2D,
         "Delete": 0x2E, "Space": 0x20}
NAMED.update({"F%d" % i: 0x6F + i for i in range(1, 13)})


def parse(text):
    """(modifiers, virtual key) or None if the text is not a shortcut."""
    parts = [p.strip() for p in str(text).replace(" ", "").split("+") if p.strip()]
    if not parts:
        return None
    mod = 0
    for p in parts[:-1]:
        hit = [m for name, m in MODS if name.lower() == p.lower()]
        if not hit:
            return None
        mod |= hit[0]
    k = parts[-1]
    if len(k) == 1 and k.isalnum():
        return mod, ord(k.upper())
    for name, vk in NAMED.items():
        if name.lower() == k.lower():
            return mod, vk
    return None


def text(mod, vk):
    names = [name for name, m in MODS if mod & m]
    key = next((n for n, v in NAMED.items() if v == vk), None) or chr(vk)
    return "+".join(names + [key])
