#!/usr/bin/env python3
"""Cleffy v2 image data: three synthetic families and their evaluation sets. Pure PIL, deterministic, no network.

usage: build_v2.py OUT_DIR --records RECORDS_JSONL --labels LABELS_DIR --eval EVAL_V2_DIR
         [--n-text 14000 --n-ui 14000 --n-visual 7000 --eval-ui 600 --eval-visual 600 --eval-text 250] [--seed 7]

Writes OUT_DIR/img/{txt,ui,vis,ev}/*.png, OUT_DIR/records-v2.jsonl (build_train.py record format, "images" are paths under
OUT_DIR/img: set CLEFFY_IMAGE_ROOT to it), OUT_DIR/labels-v2/clef-flash.jsonl|clef.jsonl (teacher targets for the text-render
family, copied from the text record they were rendered from) and OUT_DIR/eval-v2img/<task>.jsonl (single-question evaluation
items named "label", like eval-v2). Families:
  txt  a v1 training record whose state is rendered as a picture (empty text state): same gold and teacher targets as the text
       record, so the image path learns to read a state it could already decide on.
  ui   synthetic screens (forms, login, error pages, dashboards, dialogs, loading and empty states) with exact gold from the
       template: did the action succeed, which kind of screen is it, how broken does it look.
  vis  procedural shapes: dominant colour, dominant shape, count, is a given shape/colour present, where the largest shape is.
Everything is generated here from templates and public v1 records; no private data and no third-party images.
"""
import argparse, gzip, json, os, random, textwrap
from PIL import Image, ImageDraw, ImageFilter, ImageFont


def find_fonts():
    import glob
    cands = {"sans": ["DejaVuSans.ttf"], "bold": ["DejaVuSans-Bold.ttf"], "serif": ["DejaVuSerif.ttf"], "mono": ["DejaVuSansMono.ttf"]}
    roots = ["/usr/share/fonts/truetype/dejavu"]
    try:
        import matplotlib
        roots.append(os.path.join(matplotlib.get_data_path(), "fonts", "ttf"))
    except Exception:
        pass
    out = {}
    for kind, names in cands.items():
        for r in roots:
            for n in names:
                if os.path.exists(os.path.join(r, n)):
                    out[kind] = os.path.join(r, n)
                    break
            if kind in out:
                break
    if not {"sans", "bold"} <= set(out):
        raise SystemExit("DejaVu fonts not found")
    out.setdefault("serif", out["sans"]); out.setdefault("mono", out["sans"])
    return out


FONTS = find_fonts()
_FC = {}


def font(kind, size):
    key = (kind, size)
    if key not in _FC:
        _FC[key] = ImageFont.truetype(FONTS[kind], size)
    return _FC[key]


def wrap_px(d, text, f, width):
    words, lines, cur = text.split(), [], ""
    for w in words:
        t = (cur + " " + w).strip()
        if d.textlength(t, font=f) <= width or not cur:
            cur = t
        else:
            lines.append(cur); cur = w
    return lines + [cur] if cur else lines


# ------------------------------------------------------------------ family txt: a text state as a picture
def render_text(text, rng):
    dark = rng.random() < 0.25
    bg = (24, 26, 31) if dark else rng.choice([(255, 255, 255), (250, 248, 240), (245, 245, 245), (255, 252, 235)])
    fg = (235, 235, 235) if dark else rng.choice([(0, 0, 0), (30, 30, 40), (50, 40, 30)])
    kind = "mono" if text.lstrip().startswith(("{", "[")) else rng.choice(["sans", "sans", "serif", "mono"])
    size = rng.choice([16, 18, 20, 22, 24, 26])
    width = rng.choice([560, 640, 720, 800])
    margin = rng.randint(14, 32)
    tmp = ImageDraw.Draw(Image.new("RGB", (8, 8)))
    f = font(kind, size)
    lines = []
    for para in text.split("\n"):
        lines += wrap_px(tmp, para, f, width - 2 * margin) or [""]
    lh = int(size * rng.choice([1.25, 1.35, 1.5]))
    img = Image.new("RGB", (width, margin * 2 + lh * len(lines)), bg)
    d = ImageDraw.Draw(img)
    for i, line in enumerate(lines):
        d.text((margin, margin + lh * i), line, fill=fg, font=f)
    if rng.random() < 0.15:
        img = img.filter(ImageFilter.GaussianBlur(0.6))
    return img


# ------------------------------------------------------------------ family ui: synthetic screens
APPS = ["Northwind", "Lumen", "Harbor", "Cedar", "Pixel Forge", "Orbit", "Tidewater", "Granite", "Juniper", "Atlas Cloud", "Brightpath"]
ITEMS = ["order", "invoice", "profile", "booking", "report", "subscription", "ticket", "backup", "payment", "message"]
FIELDS = [("Full name", "Alex Morgan"), ("Email", "alex@example.com"), ("Phone", "555 0142"), ("Street", "12 Main St"), ("City", "Springfield"),
          ("Postal code", "04017"), ("Card number", "4242 4242 4242 4242"), ("Company", "Example Ltd"), ("Username", "amorgan"), ("Quantity", "2")]
THEMES = [dict(bg=(244, 246, 249), card=(255, 255, 255), fg=(30, 34, 40), mute=(110, 118, 128), line=(208, 214, 222), accent=(37, 99, 235), dark=False),
          dict(bg=(27, 29, 35), card=(40, 43, 51), fg=(235, 237, 242), mute=(150, 156, 168), line=(70, 74, 86), accent=(96, 165, 250), dark=True),
          dict(bg=(250, 245, 238), card=(255, 253, 249), fg=(48, 38, 30), mute=(130, 115, 100), line=(224, 212, 196), accent=(194, 90, 30), dark=False),
          dict(bg=(236, 244, 240), card=(250, 254, 252), fg=(24, 48, 40), mute=(90, 120, 108), line=(190, 214, 204), accent=(16, 120, 90), dark=False)]
GOOD = (46, 125, 50); BAD = (198, 40, 40); WARN = (230, 126, 0); INFO = (21, 101, 192)
SUCCESS_MSG = ["Changes saved", "{item} created successfully", "Your {item} was submitted", "Payment received. Thank you", "Message sent",
               "Upload complete", "{item} updated", "All done: {item} confirmed"]
VALID_MSG = ["Please enter a valid email address", "Password must be at least 8 characters", "This field is required",
             "Postal code is not valid", "Card number is incomplete", "Phone number must contain digits only", "Quantity must be between 1 and 10"]
LOGIN_MSG = ["Incorrect password. Try again", "Account locked after 5 failed attempts", "No account found with that email",
             "Your session expired. Please sign in again", "Two-factor code is invalid"]
SERVER_MSG = [("500", "Internal Server Error", "Something went wrong on our end. Please try again later."),
              ("503", "Service Unavailable", "We are experiencing high traffic. Please try again in a few minutes."),
              ("504", "Gateway Timeout", "The request took too long to complete."),
              ("502", "Bad Gateway", "The server received an invalid response.")]
CLASSES = {
    "success_confirmation": "A message confirms the requested action completed",
    "validation_error": "The form rejected the input with a validation message",
    "login_failure": "A sign-in attempt failed",
    "server_error": "A server or service error page",
    "not_found": "A page not found (404) screen",
    "access_denied": "A permission or access denied screen",
    "loading": "The page is still loading",
    "empty_state": "A page with no content or no results",
    "normal_page": "An ordinary working page with nothing wrong",
    "service_degraded": "A dashboard where one or more services are degraded or down",
    "confirmation_dialog": "A dialog asking the user to confirm an action",
}
BROKEN = {"success_confirmation": 0, "normal_page": 0, "confirmation_dialog": 0, "validation_error": 1, "login_failure": 1, "empty_state": 1,
          "loading": 2, "not_found": 3, "access_denied": 3, "server_error": 4}
BROKEN_LABELS = ["not at all", "slightly", "moderately", "badly", "completely"]


def _bar(d, th, W, title, app):
    d.rectangle([0, 0, W, 38], fill=th["card"]); d.line([0, 38, W, 38], fill=th["line"])
    d.text((16, 9), app, fill=th["fg"], font=font("bold", 17))
    for i, nav in enumerate(["Home", "Orders", "Help"]):
        d.text((W - 220 + i * 70, 11), nav, fill=th["mute"], font=font("sans", 14))


def _banner(d, W, y, text, color, rng, th):
    if rng.random() < 0.12:   # sometimes the colour does not match the meaning: the words decide
        color = rng.choice([INFO, WARN, BAD, GOOD])
    tint = tuple(int(c * 0.3 + 25) for c in color) if th["dark"] else tuple(int(255 - (255 - c) * 0.14) for c in color)
    d.rounded_rectangle([24, y, W - 24, y + 40], radius=6, fill=tint, outline=color)
    d.text((38, y + 11), text, fill=color if not th["dark"] else (240, 240, 240), font=font("bold", 15))
    return y + 52


def _form(d, th, W, y, rng, errors=()):
    n = rng.randint(2, 4)
    for i, (label, value) in enumerate(rng.sample(FIELDS, n)):
        d.text((40, y), label, fill=th["mute"], font=font("sans", 13))
        bad = i in errors
        d.rounded_rectangle([40, y + 18, W - 40, y + 50], radius=5, fill=th["card"], outline=BAD if bad else th["line"], width=2 if bad else 1)
        d.text((52, y + 26), "" if bad and rng.random() < 0.5 else value, fill=th["fg"], font=font("sans", 15))
        y += 62
        if bad:
            d.text((44, y - 10), rng.choice(VALID_MSG), fill=BAD, font=font("sans", 12)); y += 16
    return y


def _button(d, th, W, y, label, color=None):
    d.rounded_rectangle([40, y, 40 + 150, y + 38], radius=6, fill=color or th["accent"])
    d.text((40 + 75 - d.textlength(label, font=font("bold", 15)) / 2, y + 10), label, fill=(255, 255, 255), font=font("bold", 15))


def make_ui(cls, rng):
    th = rng.choice(THEMES)
    W, H = rng.choice([(640, 400), (720, 450), (560, 360), (800, 500)])
    img = Image.new("RGB", (W, H), th["bg"]); d = ImageDraw.Draw(img)
    app, item = rng.choice(APPS), rng.choice(ITEMS)
    _bar(d, th, W, "", app)
    y = 56
    degraded = 0
    if cls == "success_confirmation":
        y = _banner(d, W, y, rng.choice(SUCCESS_MSG).format(item=item.capitalize()), GOOD, rng, th)
        d.text((40, y), f"{item.capitalize()} details", fill=th["fg"], font=font("bold", 20)); y += 40
        y = _form(d, th, W, y, rng); _button(d, th, W, min(y + 4, H - 56), "Done")
    elif cls == "validation_error":
        errs = rng.sample(range(2), rng.randint(1, 2))
        y = _banner(d, W, y, f"Please fix {len(errs)} error{'s' if len(errs) > 1 else ''} below", BAD, rng, th)
        y = _form(d, th, W, y, rng, errors=errs); _button(d, th, W, min(y + 2, H - 56), "Submit")
    elif cls == "login_failure":
        cw, ch = 360, 250; x0, y0 = (W - cw) // 2, 70
        d.rounded_rectangle([x0, y0, x0 + cw, y0 + ch], radius=10, fill=th["card"], outline=th["line"])
        d.text((x0 + 24, y0 + 18), "Sign in", fill=th["fg"], font=font("bold", 22))
        d.text((x0 + 24, y0 + 56), rng.choice(LOGIN_MSG), fill=BAD, font=font("sans", 13))
        for k, ph in enumerate(["Email", "Password"]):
            d.rounded_rectangle([x0 + 24, y0 + 88 + k * 52, x0 + cw - 24, y0 + 124 + k * 52], radius=5, outline=th["line"], fill=th["bg"])
            d.text((x0 + 36, y0 + 98 + k * 52), ph if k else "alex@example.com", fill=th["mute"], font=font("sans", 14))
        _button(d, th, W, y0 + 196, "Sign in")
    elif cls in ("server_error", "not_found", "access_denied"):
        if cls == "server_error":
            code, title, body = rng.choice(SERVER_MSG)
        elif cls == "not_found":
            code, title, body = "404", rng.choice(["Page not found", "Not Found", "We can't find that page"]), "The page you are looking for does not exist or has moved."
        else:
            code, title, body = rng.choice(["403", "401"]), rng.choice(["Access denied", "Forbidden", "Permission required"]), "You do not have permission to view this page."
        d.text((W // 2 - d.textlength(code, font=font("bold", 72)) / 2, 110), code, fill=th["mute"] if cls != "server_error" else BAD, font=font("bold", 72))
        d.text((W // 2 - d.textlength(title, font=font("bold", 24)) / 2, 205), title, fill=th["fg"], font=font("bold", 24))
        for i, line in enumerate(wrap_px(d, body, font("sans", 15), W - 160)):
            d.text((W // 2 - d.textlength(line, font=font("sans", 15)) / 2, 245 + 22 * i), line, fill=th["mute"], font=font("sans", 15))
    elif cls == "loading":
        for i in range(rng.randint(4, 6)):
            wd = rng.randint(W // 3, W - 120)
            d.rounded_rectangle([40, y, 40 + wd, y + 18], radius=5, fill=th["line"]); y += 34
        cx, cy = W // 2, H - 70
        for k in range(8):
            ang = k * 0.785
            import math
            d.ellipse([cx + 22 * math.cos(ang) - 4, cy + 22 * math.sin(ang) - 4, cx + 22 * math.cos(ang) + 4, cy + 22 * math.sin(ang) + 4],
                      fill=tuple(int(c * (0.3 + 0.7 * k / 8) + b * (0.7 - 0.7 * k / 8)) for c, b in zip(th["accent"], th["bg"])))
        d.text((cx - 36, cy + 34), rng.choice(["Loading...", "Please wait", "Fetching data..."]), fill=th["mute"], font=font("sans", 14))
    elif cls == "empty_state":
        d.rounded_rectangle([W // 2 - 40, 120, W // 2 + 40, 190], radius=12, outline=th["line"], width=3)
        msg = rng.choice(["No results found", "Nothing here yet", "You have no " + item + "s", "No items match your filters"])
        d.text((W // 2 - d.textlength(msg, font=font("bold", 20)) / 2, 215), msg, fill=th["fg"], font=font("bold", 20))
        d.text((W // 2 - 120, 250), "Try changing your search or add one", fill=th["mute"], font=font("sans", 14))
    elif cls == "normal_page" or cls == "service_degraded":
        d.text((40, y), "Services" if cls == "service_degraded" else rng.choice(["Overview", "Your " + item + "s", "Recent activity"]), fill=th["fg"], font=font("bold", 20)); y += 40
        names = ["API", "Database", "Queue", "Search", "Storage", "Email"]; rng.shuffle(names)
        bad_n = rng.choice([1, 1, 2, 3]) if cls == "service_degraded" else 0
        states = ["ok"] * (6 - bad_n) + [rng.choice(["degraded", "down"]) for _ in range(bad_n)]; rng.shuffle(states)
        degraded = sum(s != "ok" for s in states)
        colors = {"ok": GOOD, "degraded": WARN, "down": BAD}
        for i in range(6):
            cx0, cy0 = 40 + (i % 3) * ((W - 80) // 3), y + (i // 3) * 86
            cw = (W - 80) // 3 - 12
            d.rounded_rectangle([cx0, cy0, cx0 + cw, cy0 + 74], radius=8, fill=th["card"], outline=th["line"])
            d.text((cx0 + 12, cy0 + 10), names[i], fill=th["fg"], font=font("bold", 15))
            c = colors[states[i]]
            d.rounded_rectangle([cx0 + 12, cy0 + 40, cx0 + 12 + 78, cy0 + 62], radius=11, fill=c)
            d.text((cx0 + 22, cy0 + 44), {"ok": "Operational", "degraded": "Degraded", "down": "Down"}[states[i]][:11], fill=(255, 255, 255), font=font("bold", 11))
        if cls == "normal_page" and rng.random() < 0.5:
            for i in range(5):
                h = rng.randint(20, 80); d.rectangle([60 + i * 40, H - 24 - h, 86 + i * 40, H - 24], fill=th["accent"])
    elif cls == "confirmation_dialog":
        for i in range(3):
            d.rounded_rectangle([40, 70 + i * 70, W - 40, 120 + i * 70], radius=6, fill=th["card"], outline=th["line"])
        ov = Image.new("RGBA", (W, H), (0, 0, 0, 120)); img.paste(ov, (0, 0), ov); d = ImageDraw.Draw(img)
        cw, ch = 380, 160; x0, y0 = (W - cw) // 2, (H - ch) // 2
        d.rounded_rectangle([x0, y0, x0 + cw, y0 + ch], radius=10, fill=th["card"])
        d.text((x0 + 22, y0 + 20), rng.choice(["Delete this " + item + "?", "Discard changes?", "Cancel your " + item + "?"]), fill=th["fg"], font=font("bold", 18))
        d.text((x0 + 22, y0 + 54), "This action cannot be undone.", fill=th["mute"], font=font("sans", 13))
        d.rounded_rectangle([x0 + 22, y0 + 100, x0 + 130, y0 + 138], radius=6, outline=th["line"]); d.text((x0 + 56, y0 + 111), "Cancel", fill=th["fg"], font=font("sans", 14))
        d.rounded_rectangle([x0 + 146, y0 + 100, x0 + 254, y0 + 138], radius=6, fill=BAD); d.text((x0 + 178, y0 + 111), "Confirm", fill=(255, 255, 255), font=font("bold", 14))
    if rng.random() < 0.2:
        img = img.filter(ImageFilter.GaussianBlur(0.5))
    broken = BROKEN.get(cls, 2 if degraded == 1 else 3)
    return img, broken


def log_for(cls, rng):
    """A short action log in the state field, sometimes empty, sometimes misleading (the screen decides)."""
    r = rng.random()
    if r < 0.45:
        return ""
    acts = ["clicked Submit", "pressed Save", "opened the page", "clicked Sign in", "refreshed the page", "clicked Delete"]
    if r < 0.9:
        return f"Last user action: {rng.choice(acts)}."
    return rng.choice(["The user reports that everything worked.", "Automated check: no problems detected.", "Note: the user thinks something is wrong."])


UI_QUESTIONS = {
    "succeeded": {"type": "noul", "instructions": "Does the screen show that the requested action completed successfully?"},
    "screen_state": {"type": "choice", "instructions": "Which kind of screen is shown?", "criteria": dict(CLASSES)},
    "brokenness": {"type": "score", "instructions": "How broken does the page look to the user?", "criteria": list(BROKEN_LABELS)},
}


def ui_record(rid, rng, path_root, rel):
    cls = rng.choice(list(CLASSES))
    img, broken = make_ui(cls, rng)
    img.save(os.path.join(path_root, rel))
    gold = {"succeeded": {"true": float(cls == "success_confirmation"), "false": float(cls != "success_confirmation")},
            "screen_state": {k: float(k == cls) for k in CLASSES},
            "brokenness": {str(i): float(i == broken) for i in range(5)}}
    rec = {"id": rid, "source": "v2/ui", "variant": "canonical", "weight": 1.0,
           "record": {"state": log_for(cls, rng), "images": [rel], "questions": json.loads(json.dumps(UI_QUESTIONS))}, "gold": gold}
    return rec, cls


# ------------------------------------------------------------------ family vis: procedural shapes
COLORS = {"red": (214, 40, 40), "green": (46, 160, 67), "blue": (37, 99, 235), "yellow": (234, 179, 8), "purple": (126, 34, 206), "orange": (234, 100, 12), "black": (20, 20, 20)}
SHAPES = ["circle", "square", "triangle"]


def draw_shape(d, shape, color, cx, cy, r):
    if shape == "circle":
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=color)
    elif shape == "square":
        d.rectangle([cx - r, cy - r, cx + r, cy + r], fill=color)
    else:
        d.polygon([(cx, cy - r), (cx - r, cy + r), (cx + r, cy + r)], fill=color)


def make_vis(rng):
    W, H = 512, 384
    bg = rng.choice([(255, 255, 255), (240, 240, 240), (225, 232, 240), (250, 245, 230)])
    img = Image.new("RGB", (W, H), bg); d = ImageDraw.Draw(img)
    while True:
        n = rng.randint(3, 12)
        items = [(rng.choice(SHAPES), rng.choice(list(COLORS))) for _ in range(n)]
        cc = sorted(((sum(c == k for _, c in items), k) for k in COLORS), reverse=True)
        sc = sorted(((sum(s == k for s, _ in items), k) for k in SHAPES), reverse=True)
        if cc[0][0] > cc[1][0] and sc[0][0] > sc[1][0]:
            break
    placed, info = [], []
    for shape, color in items:
        for _ in range(60):
            r = rng.randint(16, 42); cx, cy = rng.randint(r + 4, W - r - 4), rng.randint(r + 4, H - r - 4)
            if all((cx - px) ** 2 + (cy - py) ** 2 > (r + pr + 6) ** 2 for px, py, pr in placed):
                break
        placed.append((cx, cy, r)); draw_shape(d, shape, COLORS[color], cx, cy, r); info.append((shape, color, cx, cy, r))
    big = max(info, key=lambda t: t[4])
    # the largest must be unique so "where" is unambiguous
    if sum(t[4] == big[4] for t in info) > 1:
        return make_vis(rng)
    quad = ("top" if big[3] < H / 2 else "bottom") + "-" + ("left" if big[2] < W / 2 else "right")
    return img, items, cc[0][1], sc[0][1], quad


def vis_record(rid, rng, root, rel, keep_all=False):
    img, items, dom_c, dom_s, quad = make_vis(rng)
    img.save(os.path.join(root, rel))
    count = min(len(items), 9)   # 9 stands for "9 or more"
    s, c = rng.choice(SHAPES), rng.choice(list(COLORS))
    present = any(sh == s and co == c for sh, co in items)
    qs = {"dominant_colour": {"type": "choice", "instructions": "Which colour do most of the shapes have?", "criteria": {k: None for k in COLORS}},
          "dominant_shape": {"type": "choice", "instructions": "Which shape appears most often?", "criteria": {k: None for k in SHAPES}},
          "shape_count": {"type": "score", "instructions": "How many shapes are in the image?", "criteria": [str(i) for i in range(9)] + ["9 or more"]},
          "has_shape": {"type": "noul", "instructions": f"Is there a {c} {s} in the image?"},
          "largest_position": {"type": "choice", "instructions": "In which quarter of the image is the largest shape?",
                               "criteria": {k: None for k in ("top-left", "top-right", "bottom-left", "bottom-right")}}}
    gold = {"dominant_colour": {k: float(k == dom_c) for k in COLORS}, "dominant_shape": {k: float(k == dom_s) for k in SHAPES},
            "shape_count": {str(i): float(i == count) for i in range(10)}, "has_shape": {"true": float(present), "false": float(not present)},
            "largest_position": {k: float(k == quad) for k in ("top-left", "top-right", "bottom-left", "bottom-right")}}
    keep = list(qs) if keep_all else rng.sample(list(qs), rng.randint(2, 5))
    qs = {k: qs[k] for k in keep}; gold = {k: gold[k] for k in keep}
    state = rng.choice(["", "", "A diagram of coloured shapes."])
    return {"id": rid, "source": "v2/vis", "variant": "canonical", "weight": 1.0,
            "record": {"state": state, "images": [rel], "questions": qs}, "gold": gold}, (dom_c, dom_s, quad)


# ------------------------------------------------------------------ driver
def one_question(rec, qid):
    """An evaluation item with a single question named 'label' (like eval-v2) from one question of a record."""
    q = rec["record"]["questions"][qid]
    g = rec["gold"][qid]
    label = max(g, key=g.get)
    return {"id": rec["id"], "task": rec["source"].split("/")[-1], "variant": "canonical", "label": label,
            "record": {"state": rec["record"]["state"], "images": rec["record"]["images"], "questions": {"label": q}}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("--records"); ap.add_argument("--labels"); ap.add_argument("--eval")
    ap.add_argument("--n-text", type=int, default=14000); ap.add_argument("--n-ui", type=int, default=14000); ap.add_argument("--n-visual", type=int, default=7000)
    ap.add_argument("--eval-ui", type=int, default=600); ap.add_argument("--eval-visual", type=int, default=600); ap.add_argument("--eval-text", type=int, default=250)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    root = os.path.join(a.out, "img")
    for sub in ("txt", "ui", "vis", "ev"):
        os.makedirs(os.path.join(root, sub), exist_ok=True)
    os.makedirs(os.path.join(a.out, "labels-v2"), exist_ok=True); os.makedirs(os.path.join(a.out, "eval-v2img"), exist_ok=True)
    rng = random.Random(a.seed)
    out = open(os.path.join(a.out, "records-v2.jsonl"), "w")
    # ---- ui and vis, training
    counts = {}
    for i in range(a.n_ui):
        rec, cls = ui_record(f"v2ui-{i:06d}", random.Random(rng.random()), root, f"ui/{i:06d}.png")
        out.write(json.dumps(rec) + "\n"); counts[cls] = counts.get(cls, 0) + 1
    for i in range(a.n_visual):
        rec, _ = vis_record(f"v2vis-{i:06d}", random.Random(rng.random()), root, f"vis/{i:06d}.png")
        out.write(json.dumps(rec) + "\n")
    # ---- txt: render short v1 canonical states; teacher targets are copied from the text record
    teacher = {}
    if a.labels:
        for name in ("clef-flash", "clef"):
            p = os.path.join(a.labels, f"{name}.jsonl")
            if os.path.exists(p):
                teacher[name] = {}
                for line in open(p):
                    r = json.loads(line); teacher[name][r["id"]] = r["probs"]
    cands = []
    op = gzip.open if a.records.endswith(".gz") else open
    for line in op(a.records, "rt"):
        r = json.loads(line)
        st = r["record"]["state"]
        if r.get("variant") != "canonical" or not isinstance(st, str) or not (40 <= len(st) <= 900) or r["record"].get("images"):
            continue
        if any(r["id"] in t for t in teacher.values()) or not teacher:
            cands.append(r)
    rng.shuffle(cands)
    lab_out = {k: open(os.path.join(a.out, "labels-v2", f"{k}.jsonl"), "w") for k in teacher}
    srcs = {}
    for i, r in enumerate(cands[: a.n_text]):
        rel = f"txt/{i:06d}.png"
        render_text(r["record"]["state"], random.Random(rng.random())).save(os.path.join(root, rel))
        nid = "v2txt-" + r["id"].replace(":", "_")
        rec = {"id": nid, "source": "v2/txt/" + r["source"], "variant": "canonical", "weight": r.get("weight", 1.0),
               "record": {"state": "", "images": [rel], "questions": r["record"]["questions"]}, "gold": r["gold"]}
        out.write(json.dumps(rec) + "\n")
        srcs[r["source"]] = srcs.get(r["source"], 0) + 1
        for k, t in teacher.items():
            if r["id"] in t:
                lab_out[k].write(json.dumps({"id": nid, "probs": t[r["id"]]}) + "\n")
    out.close()
    for f in lab_out.values():
        f.close()
    # ---- evaluation sets (held-out seeds; the text-render sets reuse eval-v2 canonical items)
    erng = random.Random(a.seed + 1000)
    with open(os.path.join(a.out, "eval-v2img", "ui.jsonl"), "w") as f:
        for i in range(a.eval_ui):
            rec, cls = ui_record(f"ev-ui-{i:05d}", random.Random(erng.random()), root, f"ev/ui-{i:05d}.png")
            f.write(json.dumps(one_question(rec, "screen_state")) + "\n")
    with open(os.path.join(a.out, "eval-v2img", "visual.jsonl"), "w") as f:
        for i in range(a.eval_visual):
            rec, _ = vis_record(f"ev-vis-{i:05d}", random.Random(erng.random()), root, f"ev/vis-{i:05d}.png", keep_all=True)
            f.write(json.dumps(one_question(rec, erng.choice(["dominant_colour", "dominant_shape", "largest_position"]))) + "\n")
    if a.eval:
        for task in ("ag_news", "banking77", "clinc150", "emotion"):
            items = [json.loads(l) for l in open(os.path.join(a.eval, f"{task}.jsonl"))]
            items = [it for it in items if it["variant"] == "canonical"][: a.eval_text]
            with open(os.path.join(a.out, "eval-v2img", f"{task}_img.jsonl"), "w") as f:
                for j, it in enumerate(items):
                    rel = f"ev/{task}-{j:05d}.png"
                    render_text(it["record"]["state"], random.Random(erng.random())).save(os.path.join(root, rel))
                    it = json.loads(json.dumps(it)); it["id"] = f"{it['id']}-img"; it["task"] = task + "_img"
                    it["record"]["images"] = [rel]; it["record"]["state"] = ""
                    f.write(json.dumps(it) + "\n")
    print(json.dumps({"ui_classes": counts, "txt_sources": srcs}))


if __name__ == "__main__":
    main()
