#!/usr/bin/env python3
"""
Decide from file and folder names which recordings show mitochondria. The files themselves are never opened.

A name is searched for
  1. words that mean a mitochondrial label (mls, mito, cox8, tomm20)
  2. the lab's plasmid numbers (abc01 = ABC001), which are looked up in the plasmid table
  3. dyes and proteins that only hint at mitochondria (TMRM, MitoTracker, Drp1 ...). They always go to a person
All words, colours and column names are in config/construct_lexicon.json: change that file, not this one.

The answer is one of
  MITO                    a mitochondrial label that is always on
  MITO_PHOTOACTIVATABLE   only labels that must be switched on by light, or that change colour
  NOT_MITO                known plasmids, none of them mitochondrial
  REVIEW                  a person has to decide

Writes to --out: mito_classification.csv (all files) and mito_review.csv (REVIEW only, the most likely ones first)

  python scripts/classify_construct.py --plasmid-csv TABLE.csv --scan-dir FOLDER --out DIR [--overrides corrections.csv]

Needs only Python itself, and also runs on Windows. docs/manuals/construct_filter_guide.md explains how to use it.
"""

import argparse
import csv
import fnmatch
import json
import os
import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

WORD_LIST = Path(__file__).resolve().parents[1] / "config" / "construct_lexicon.json"
LABELS = ("MITO", "MITO_PHOTOACTIVATABLE", "NOT_MITO", "REVIEW")
COLUMNS = ["rel_path", "label", "review_priority", "mito_fp", "fp_class", "mito_color", "red_mito_flag", "matched_ids", "evidence", "reasons"]
STRONG_WORDS = ("mls", "mito", "mit0", "cox8", "tomm20", "tom20")
BETWEEN = "-_: \t."         # may stand between a word and the protein it is fused to


class InputError(ValueError):
    """A list or table that cannot be used."""


@dataclass(frozen=True)
class Protein:
    """A fluorescent protein."""
    name: str
    kind: str = "unknown"
    color: str = "unknown"
    note: str = ""


@dataclass
class Word:
    token: str
    evidence: str
    patterns: list


@dataclass
class Plasmid:
    """One plasmid. Lines of the table with the same number are put together."""
    ids: list = field(default_factory=list)
    names: list = field(default_factory=list)
    places: list = field(default_factory=list)          # where in the cell it goes, as written in the table
    proteins: list = field(default_factory=list)
    is_mito: bool = False
    mito_protein: Protein = None

    @property
    def name(self):
        return " | ".join(dict.fromkeys(n for n in self.names if n))

    @property
    def place(self):
        return "/".join(dict.fromkeys(p or "blank" for p in self.places)) or "blank"


@dataclass
class Table:
    """Plasmids by number: (letters, number, addition), for example ("abc", 1, ""). Addgene numbers have no letters."""
    plasmids: dict = field(default_factory=dict)
    notes: list = field(default_factory=list)

    def prefixes(self):
        """The longest first, so that a short one is not found inside it."""
        return sorted(dict.fromkeys(letters for letters, _, _ in self.plasmids if letters), key=len, reverse=True)

    def additions(self, letters, number):
        return {a for l, n, a in self.plasmids if (l, n) == (letters, number) and a}


@dataclass
class Call:
    rel_path: str
    label: str = "REVIEW"
    review_priority: str = "normal"
    mito_fp: str = ""
    fp_class: str = "unknown"
    mito_color: str = "unknown"
    red_mito_flag: bool = False
    matched_ids: str = ""
    evidence: str = ""
    reasons: str = ""

    def row(self):
        return {**vars(self), "red_mito_flag": str(self.red_mito_flag).upper()}


@dataclass
class Evidence:
    """Something in the name that means mitochondria, and the protein that belongs to it."""
    what: str
    name: str
    protein: Protein

    def __str__(self):
        return f"{self.what} {self.name} ({self.protein.name if self.protein else 'unknown FP'})"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--plasmid-csv", default=os.environ.get("MITO_PLASMID_CSV"), help="the lab's plasmid table (default: $MITO_PLASMID_CSV)")
    names = parser.add_mutually_exclusive_group(required=True)
    names.add_argument("--scan-dir", type=Path, help="folder with the recordings")
    names.add_argument("--names-file", type=Path, help="text file with one name per line")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--overrides", type=Path, help="corrections: a CSV with pattern,label,note")
    parser.add_argument("--lexicon", type=Path, default=WORD_LIST)
    args = parser.parse_args()
    try:
        words = load_lexicon(args.lexicon)
        table = load_construct_table(args.plasmid_csv, words) if args.plasmid_csv else None
        if table is None:
            print("[WARN] no plasmid table: only words are used", file=sys.stderr)
        else:
            print(f"plasmid table: {len(table.plasmids)} plasmids")
            for note in table.notes:
                print(f"  note: {note}")
        overrides = load_overrides(args.overrides)
        files = list(scan_directory(args.scan_dir, words)) if args.scan_dir else read_names(args.names_file)
    except InputError as error:
        print(f"[ERROR] {error}", file=sys.stderr)
        return 2
    calls = [classify_name(name, table, words, overrides) for name in files]
    write_reports([call.row() for call in calls], args.out)
    print(f"{len(calls)} files: " + ", ".join(f"{label} {n}" for label, n in Counter(c.label for c in calls).items()) + f" -> {args.out}")
    return 0


# ---------------------------------------------------------------- the decision

def classify_name(rel_path, table, words, overrides=(), extra_names=()):
    """extra_names: more text to search, such as the names of the recordings inside a file."""
    table = table or Table()
    call = Call(rel_path=str(rel_path).replace("\\", "/"))
    keys, unknown, direct, hints = [], [], [], []
    for text in [without_extension(call.rel_path, words), *(str(n) for n in extra_names if n)]:
        found, not_found = find_ids_in_name(text, table, words)
        keys += [k for k in found if k not in keys]
        unknown += [u for u in not_found if u not in unknown]
        more_direct, more_hints = find_words(text.lower(), words)
        direct += more_direct
        hints += more_hints

    plasmids = [(key, table.plasmids[key]) for key in keys]
    mito = [Evidence("keyword", word.token, protein) for word, protein in direct]
    mito += [Evidence("plasmid", p.ids[0], p.mito_protein) for _, p in plasmids if p.is_mito and p.mito_protein]
    without_protein = [p.ids[0] for _, p in plasmids if p.is_mito and not p.mito_protein]
    others = [p for _, p in plasmids if not p.is_mito]
    # A hint counts for nothing if it is part of the name of a plasmid that was found
    explained = {word.token for word in hints if any(rx.search(p.name.lower()) for _, p in plasmids for rx in word.patterns)}
    open_hints = list(dict.fromkeys(word.token for word in hints if word.token not in explained))

    kind = lambda e: e.protein.kind if e.protein else "unknown"
    always_on = [e for e in mito if kind(e) in words.constitutive]
    by_light = [e for e in mito if kind(e) in words.photo]
    unclear = [e for e in mito if e not in always_on and e not in by_light]
    listed = lambda items: ", ".join(str(i) for i in items)
    reasons, main_evidence = [], None

    if always_on:
        call.label, main_evidence = "MITO", first_plasmid(always_on)
        reasons.append(f"Mito-targeted fluorescence: {listed(always_on)}.")
        if by_light:
            reasons.append(f"Also photoactivatable/convertible mito evidence ({listed(by_light)}); constitutive evidence wins.")
    elif by_light:
        call.label, main_evidence = "MITO_PHOTOACTIVATABLE", first_plasmid(by_light)
        reasons.append(f"Only photoactivatable/photoconvertible mito FP: {listed(by_light)}. Mito signal may be dark or change color; "
                       "excluded from the default list.")
    elif unclear and others and all(e.what == "keyword" and e.name != "mls" and not e.protein for e in unclear):
        reasons.append(f"Conflict: mito keyword {', '.join(e.name for e in unclear)} without an attached FP, but recognized plasmids are not mito "
                       f"({', '.join(p.ids[0] for p in others)}).")
    elif unclear:
        call.label, main_evidence = "MITO", unclear[0]
        reasons.append(f"Mito evidence without a recognized FP: {listed(unclear)}.")
    elif open_hints:
        call.review_priority = "high"
        reasons.append(f"Only common mito marker(s) {', '.join(open_hints)} (dye/reporter/protein not verified by the plasmid table); check by eye.")
    elif without_protein:
        call.review_priority = "high"
        reasons.append(f"Mito-localized construct(s) without a fluorescent protein ({', '.join(without_protein)}); "
                       "the mito signal must come from something else.")
    elif unknown:
        reasons.append(f"ID-like token(s) not in the plasmid table: {', '.join(unknown)}.")
    elif others:
        call.label = "NOT_MITO"
        reasons.append(f"Recognized plasmid(s) are not mito-localized: {', '.join(f'{p.ids[0]} ({p.place})' for p in others)}.")
    else:
        reasons.append("No mito keyword, plasmid ID or marker recognized in the name.")

    if call.label.startswith("MITO"):
        if open_hints:
            reasons.append(f"Also mentions common marker(s): {', '.join(open_hints)}.")
        if unknown:
            reasons.append(f"Unrecognized ID-like token(s): {', '.join(unknown)}.")
        if others:
            reasons.append(f"Non-mito plasmid(s) also present: {', '.join(p.ids[0] for p in others)}.")
        if call.label == "MITO_PHOTOACTIVATABLE" and any(e.what == "keyword" and not e.protein for e in mito):
            reasons.append("Keyword evidence without FP is consistent with the plasmid.")
    if main_evidence and main_evidence.protein:
        protein = main_evidence.protein
        call.mito_fp, call.fp_class, call.mito_color = protein.name, protein.kind, protein.color
        if protein.note:
            reasons.append(f"{protein.name}: {protein.note}")
        colors = {e.protein.color for e in (always_on if call.label == "MITO" else by_light)}
        if len(colors) > 1:
            reasons.append(f"Mito FPs in different channels ({', '.join(sorted(colors))}).")
    call.red_mito_flag = call.mito_color == "red"
    if call.red_mito_flag:
        reasons.append("RED mito channel: the pipeline assumes channel 1 = mito; check channel order.")

    evidence = list(dict.fromkeys(word.evidence for word, _ in direct))
    for (letters, _, _), p in plasmids:
        about = f"mito,{p.mito_protein.name if p.mito_protein else 'no_FP'}" if p.is_mito else p.place
        evidence.append(f"{'plasmid' if letters else words.number_name}:{p.ids[0]}({about})")
    evidence += dict.fromkeys(f"common_marker:{word.token}" + ("(explained_by_plasmid)" if word.token in explained else "") for word in hints)
    evidence += [f"unknown_id:{u}" for u in unknown]

    if call.label != "REVIEW":
        call.review_priority = ""
    correction = match_override(call.rel_path, overrides or ())
    if correction:
        evidence.insert(0, f"override:{correction['pattern']}")
        reasons.insert(0, f"Manual override '{correction['pattern']}' -> {correction['label']}" + (f" ({correction['note']})" if correction["note"] else "")
                       + f"; heuristic would say {call.label}.")
        call.label = correction["label"]
        call.review_priority = "normal" if call.label == "REVIEW" else ""
    call.matched_ids = "; ".join(f"{p.ids[0]}={p.name}" for _, p in plasmids)
    call.evidence, call.reasons = ";".join(evidence), " ".join(reasons)
    return call


def first_plasmid(evidence):
    """The table is more certain than a word."""
    return next((e for e in evidence if e.what == "plasmid"), evidence[0])


# ---------------------------------------------------------------- searching a name

def find_ids_in_name(name, table, words):
    """(plasmids of the table, things that look like plasmid numbers but are not in it)"""
    text, taken, found, unknown = name.lower(), [], [], []
    overlaps = lambda start, end: any(start < e and s < end for s, e in taken)
    for letters in table.prefixes():
        between = "[-_ ]?" if len(letters) >= words.min_letters_with_gap else ""
        for m in re.finditer(rf"(?<![a-z]){re.escape(letters)}{between}(\d+)(?!\d)(?:[-_.](\d+(?:\.\d+)?)(?!\d))?", text):
            number, addition = int(m[1]), m[2] or ""
            start, end = m.start(), m.end(1)
            if overlaps(start, m.end()):
                continue
            known = table.additions(letters, number)
            if addition in known:
                found.append((letters, number, addition))
                end = m.end()
            elif (letters, number, "") in table.plasmids:
                found.append((letters, number, ""))
            elif known:
                unknown.append(f"{m[0]}(ambiguous:{'/'.join(sorted(known))})")
            elif len(letters) >= words.min_letters_unknown and letters not in words.letters_to_ignore:
                unknown.append(m[0][:end - start])
            else:
                continue
            taken.append((start, end))
    for m in re.finditer(rf"(?<!\d)\d{{{words.min_digits},{words.max_digits}}}(?!\d)", text):      # Addgene numbers; dates are longer
        if ("", int(m[0]), "") in table.plasmids and not overlaps(*m.span()):
            found.append(("", int(m[0]), ""))
    return list(dict.fromkeys(found)), list(dict.fromkeys(unknown))


def find_words(text, words):
    """([(word that means mitochondria, the protein fused to it)], [words that only hint at them])"""
    hits = [(m.span(), word) for word in words.hints for rx in word.patterns for m in rx.finditer(text)]
    overlaps = lambda span, others: any(span[0] < e and s < span[1] for s, e in others)
    direct, taken = [], []
    for word in words.direct:
        for rx in word.patterns:
            for m in rx.finditer(text):
                # "mito" inside "mitotracker" is the dye, not the label
                if not overlaps(m.span(), [span for span, _ in hits]) and not overlaps(m.span(), taken):
                    taken.append(m.span())
                    direct.append((word, protein_beside(text, *m.span(), words)))
    hints = []
    for (start, end), word in sorted(hits, key=lambda hit: hit[0][0] - hit[0][1]):      # the longest first
        if not any(s <= start and end <= e for (s, e), _ in hints):
            hints.append(((start, end), word))
    return direct, [word for _, word in sorted(hints, key=lambda hit: hit[0])]


def protein_beside(text, start, end, words):
    """The protein right after a word, else the one right before it. One or two digits in between are allowed (mito7EGFP, CEPIA4mt)."""
    after = re.compile(f"[{re.escape(BETWEEN)}]*").match(text, end).end()
    digits = re.compile(r"\d{1,2}[-_: .]*").match(text, after)
    for place in (after, digits.end() if digits else None):
        if place is not None and (found := protein_at(text, place, words)):
            return found
    before = len(text[:start].rstrip(BETWEEN))
    digits = re.search(r"\d{1,2}$", text[:before])
    return protein_until(text, before, words) or (protein_until(text, digits.start(), words) if digits else None)


def protein_at(text, start, words):
    """The longest protein name that begins here."""
    hits = [(m.end(), -i) for i, (rx, _) in enumerate(words.proteins) if (m := rx.match(text, start))]
    return words.proteins[-max(hits)[1]][1] if hits else None


def protein_until(text, end, words):
    """The longest protein name that ends here."""
    for start in range(max(0, end - 24), end):
        for rx, protein in words.proteins:
            if rx.fullmatch(text, start, end):
                return protein
    return None


# ---------------------------------------------------------------- the word list

@dataclass
class Words:
    direct: list
    hints: list
    proteins: list              # [(pattern, Protein)]
    markers: list               # words that mean mitochondria in the name of a plasmid
    constitutive: set
    photo: set
    columns: dict
    places: dict                # spellings of places in the cell
    mito_place: str
    guess_from_name: bool
    min_digits: int
    max_digits: int
    number_name: str
    min_letters_with_gap: int
    min_letters_unknown: int
    letters_to_ignore: set
    extensions: list
    skip: list


def load_lexicon(path=WORD_LIST):
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8-sig"))
        ids, numbers = raw["id_matching"], raw["numeric_id"]
        return Words(
            direct=[read_word(w, "keyword") for w in raw["direct_mito_keywords"]],
            hints=[read_word(w, "common_marker") for w in raw["common_markers"]],
            proteins=[(re.compile(spelling(alias)), Protein(p["canonical"], p.get("class", "unknown"), p.get("color", "unknown"), p.get("note", "")))
                      for p in raw["fp_vocabulary"] for alias in p["aliases"]],
            markers=raw["construct_name_mito_markers"],
            constitutive=set(raw["mito_constitutive_classes"]), photo=set(raw["mito_photo_classes"]),
            columns=raw["columns"], places=raw["localization_synonyms"], mito_place=raw["mito_localization"],
            guess_from_name=raw["infer_mito_from_name_when_localization_blank"],
            min_digits=numbers["min_digits"], max_digits=numbers["max_digits"], number_name=numbers["evidence_prefix"],
            min_letters_with_gap=ids["allow_separator_for_prefix_min_len"], min_letters_unknown=ids["unknown_id_min_prefix_len"],
            letters_to_ignore=set(ids["unknown_id_ignore_prefixes"]),
            extensions=sorted(raw["file_extensions"], key=len, reverse=True), skip=raw["skip_name_patterns"])
    except (OSError, ValueError, KeyError) as error:
        raise InputError(f"word list {path} cannot be used: {error!r}") from error


def read_word(entry, kind):
    """boundary: may letters touch the word? none = on both sides, left = not before it, both = on neither side."""
    before, after = {"none": ("", ""), "left": ("(?<![a-z])", ""), "both": ("(?<![a-z])", "(?![a-z])")}[entry.get("boundary", "none")]
    return Word(entry["token"], entry.get("evidence", f"{kind}:{entry['token']}"), [re.compile(before + spelling(a) + after) for a in entry["aliases"]])


def spelling(alias):
    """mito-tracker also finds mitotracker, mito_tracker and "mito tracker"."""
    return "[-_ ]?".join(re.escape(part) for part in re.split("[-_ ]+", alias.lower()) if part)


# ---------------------------------------------------------------- the plasmid table

def load_construct_table(path, words):
    rows = read_csv(Path(path))
    header = [h.strip().lower() for h in rows[0]] if rows else []
    place_of = {name: header.index(title.strip().lower()) for name, title in words.columns.items() if title.strip().lower() in header}
    for name in ("id", "localization"):
        if name not in place_of:
            raise InputError(f"plasmid table {path} has no column '{words.columns[name]}'. It has: {rows[0] if rows else 'nothing'}")
    cell = lambda row, name: row[place_of[name]].strip() if name in place_of and place_of[name] < len(row) else ""

    table = Table()
    for line, row in enumerate(rows[1:], start=2):
        written = cell(row, "id")
        key = normalize_id(written)
        if written and key is None:
            table.notes.append(f"line {line}: '{written}' is not a plasmid number; skipped")
        if key is None:
            continue
        if key in table.plasmids:
            table.notes.append(f"line {line}: '{written}' is there twice; both lines are used")
        plasmid = table.plasmids.setdefault(key, Plasmid())
        plasmid.ids.append(written)
        plasmid.names.append(" ".join(cell(row, "name").split()))
        plasmid.places.append(" ".join(cell(row, "localization").lower().split()))
        for column in ("fp1", "fp2"):
            protein = read_protein(cell(row, column), words)
            if protein and protein not in plasmid.proteins:
                plasmid.proteins.append(protein)
    for plasmid in table.plasmids.values():
        decide_mito(plasmid, words)
    return table


def decide_mito(plasmid, words):
    """Does the plasmid label mitochondria, and with which protein?"""
    plasmid.is_mito = any(words.places.get(place) == words.mito_place for place in plasmid.places)
    if words.guess_from_name and not any(plasmid.places):                   # nothing written there: go by the name
        plasmid.is_mito = any(word in name.lower() for name in plasmid.names for word in STRONG_WORDS)
    if not plasmid.is_mito:
        return
    for name in plasmid.names:
        for marker in words.markers:
            for m in re.finditer(re.escape(marker), name.lower()):
                plasmid.mito_protein = protein_beside(name.lower(), *m.span(), words)
                if plasmid.mito_protein:
                    return
    plasmid.mito_protein = plasmid.proteins[0] if plasmid.proteins else None


def read_protein(text, words):
    """From cells such as "tagRFPt (3')" """
    first = text.splitlines()[0].strip() if text else ""
    plain = re.sub(r"\(.*?\)|\s", "", first.lower())
    return (protein_at(plain, 0, words) or Protein(first)) if plain else None


def normalize_id(text):
    """ABC001, abc01 and abc-1 are all ("abc", 1, ""); a bare number is ("", number, ""). None if it is no plasmid number."""
    text = re.sub(r"[?*\s]+$", "", (text or "").strip().lower())
    if text.isdigit():
        return "", int(text), ""
    m = re.fullmatch(r"([a-z](?:[a-z0-9]*[a-z])?)[-_ ]?(\d+)(?:[-_](\d+(?:\.\d+)?))?", text)
    return (m[1], int(m[2]), m[3] or "") if m else None


# ---------------------------------------------------------------- files

def load_overrides(path):
    """Corrections by hand. The first pattern that fits a file counts."""
    if not path:
        return []
    lines = [line for line in read_text(Path(path)).splitlines() if line.strip() and not line.lstrip().startswith("#")]
    corrections = []
    for number, row in enumerate(csv.DictReader(lines), start=1):
        row = {(k or "").strip().lower(): (v or "").strip() for k, v in row.items() if not isinstance(v, list)}
        if "pattern" not in row:
            raise InputError(f"{path} needs the columns pattern,label,note")
        label = row.get("label", "").upper()
        if row["pattern"] and label not in LABELS:
            raise InputError(f"{path}, line {number}: '{label}' is not one of {', '.join(LABELS)}")
        if row["pattern"]:
            corrections.append({"pattern": row["pattern"], "label": label, "note": row.get("note", "")})
    return corrections


def match_override(rel_path, overrides):
    path = rel_path.lower()
    for correction in overrides:
        pattern = correction["pattern"].replace("\\", "/").lower()
        if fnmatch.fnmatchcase(path, pattern) or fnmatch.fnmatchcase(path.rsplit("/", 1)[-1], pattern):
            return correction
    return None


def scan_directory(root, words):
    """All recordings below a folder. A folder that ends like a recording (SlideBook 7: .sldy) counts as one recording."""
    root = Path(root)
    if not root.is_dir():
        raise InputError(f"folder not found: {root}")
    is_recording = lambda name: name.lower().endswith(tuple(words.extensions)) and not any(fnmatch.fnmatchcase(name.lower(), p.lower()) for p in words.skip)
    for folder, subfolders, files in os.walk(root):
        found = [name for name in subfolders if is_recording(name)]
        subfolders[:] = sorted(name for name in subfolders if name not in found and not name.startswith("."))
        for name in sorted(found) + sorted(f for f in files if is_recording(f)):
            yield (Path(folder) / name).relative_to(root).as_posix()


def write_reports(rows, folder, suffix=""):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    review = sorted((r for r in rows if r["label"] == "REVIEW"), key=lambda r: (r["review_priority"] != "high", r["rel_path"].lower()))
    for name, chosen in (("mito_classification", rows), ("mito_review", review)):
        with open(folder / f"{name}{suffix}.csv", "w", encoding="utf-8", newline="") as f:
            table = csv.DictWriter(f, COLUMNS, lineterminator="\n")
            table.writeheader()
            table.writerows(chosen)


def without_extension(name, words):
    return next((name[:-len(e)] for e in words.extensions if name.lower().endswith(e)), name)


def read_names(path):
    return [line.strip() for line in read_text(path).splitlines() if line.strip() and not line.startswith("#")]


def read_csv(path):
    return list(csv.reader(read_text(path).splitlines(keepends=True)))


def read_text(path):
    """Tables saved by Excel are often not UTF-8."""
    try:
        data = Path(path).read_bytes()
    except OSError as error:
        raise InputError(f"file not found: {path}") from error
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.decode("cp1252", errors="replace")


if __name__ == "__main__":
    sys.exit(main())
