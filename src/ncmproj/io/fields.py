"""Nastran / OptiStruct bulk-data field reader (independent of any other package).

Free field (commas), small field (8 characters), large field (``*``, 16
characters) and their continuations; Nastran reals (``1.-3``); ID lists with
``THRU`` / ``BY`` / ``EXCEPT`` / ``ENDTHRU`` / ``ALL``.
"""
import re


# --------------------------------------------------------------------------
# low level parsing
# --------------------------------------------------------------------------
def nastran_float(s):
    s = s.strip()
    if not s:
        return 0.0
    try:
        return float(s)
    except ValueError:
        m = re.match(r"^([+-]?[\d.]+)([+-]\d+)$", s.replace("D", "E").replace("d", "e"))
        if m:
            return float(f"{m.group(1)}e{m.group(2)}")
        return float(s.replace("D", "E"))


def parse_int(s, default=0):
    s = str(s).strip()
    return int(s) if s else default


def split_fixed(line, large):
    name = line[:8]
    w = 16 if large else 8
    n = 4 if large else 8
    body = line[8:8 + n * w]
    return name, [body[i * w:(i + 1) * w].strip() for i in range(n)]


def free_fields(tokens):
    """Data fields of one free-field physical line: 8 fields (2..9), field 10
    (continuation marker) dropped, padded to 8."""
    t = [x.strip() for x in tokens]
    if len(t) >= 9 and (t[8] == "" or t[8][:1] in "+*"):
        t = t[:8] + t[9:]
    return t + [""] * (-len(t) % 8 if len(t) % 8 else 0) if len(t) <= 8 else t


def logical_cards(lines):
    """Yield (name, fields[2..], raw_lines) for each logical bulk card.
    Free (comma), small (8) and large (16, ``*``) field lines can be mixed;
    continuation lines start with ``+``, ``*``, ``,`` or a blank first field."""
    cur, raw = None, []
    for line in lines:
        line = line.rstrip("\n").split("$", 1)[0].rstrip()
        if not line.strip():
            continue
        first = line[:8].strip()
        free = "," in line
        cont = line[:1] in "+*," or (first == "" and not free)
        if cont and cur is not None:
            if free:
                cur[1].extend(free_fields(line.split(",")[1:]))
            else:
                large = line[:1] == "*"
                _, f = split_fixed(line.ljust(80 if not large else 72), large)
                cur[1].extend(f)
            raw.append(line)
            continue
        if cur:
            yield cur + (raw,)
        if free:
            parts = line.split(",")
            cur, raw = (parts[0].strip().rstrip("*").upper(), free_fields(parts[1:])), [line]
        else:
            large = first.endswith("*")
            name, f = split_fixed(line.ljust(80 if not large else 72), large)
            cur, raw = (name.strip().rstrip("*").upper(), list(f)), [line]
    if cur:
        yield cur + (raw,)


def expand_ids(tokens, universe=None):
    """Integer list of an ID list (Nastran / OptiStruct SET rules):

    * ``N1 THRU N2`` (``BY step``): the range;
    * ``N1 THRU N2 EXCEPT N3 N4 ... [ENDTHRU]``: IDs removed from that range;
      the exception list goes on (across lines) until ``ENDTHRU`` or an ID
      beyond N2, which starts the list again;
    * ``ALL [EXCEPT ids]`` (first entry): every ID of ``universe``.
    """
    toks = [str(t).strip().upper() for t in tokens if str(t).strip()]
    out, excl = [], set()
    i, rng_end, excepting = 0, None, False
    if toks and toks[0] == "ALL":
        out = sorted(universe or []); i = 1
        if i < len(toks) and toks[i] == "EXCEPT":
            excl.update(int(t) for t in toks[i + 1:] if t.lstrip("+-").isdigit())
        return [v for v in out if v not in excl]
    while i < len(toks):
        t = toks[i]
        if t == "THRU" and out:
            a, b = out[-1], int(toks[i + 1]); step = 1; i += 2
            if i < len(toks) and toks[i] == "BY":
                step = int(toks[i + 1]); i += 2
            out.extend(range(a + step, b + 1, step)); rng_end, excepting = b, False
            continue
        if t == "EXCEPT":
            excepting = rng_end is not None; i += 1; continue
        if t == "ENDTHRU":
            excepting = False; i += 1; continue
        try:
            v = int(t)
        except ValueError:
            i += 1; continue
        if excepting and v <= rng_end:
            excl.add(v)
        else:
            excepting = False
            out.append(v)
        i += 1
    return [v for v in out if v not in excl]

