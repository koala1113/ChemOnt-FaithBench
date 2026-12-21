"""IUPAC keyword baseline (paper §5.1): name stems/suffixes -> class, first matching rule wins.

Measures how much class information the IUPAC name leaks (RQ1). Rules were written from
nomenclature knowledge and checked only on pool molecules outside the benchmark; the
benchmark is evaluated once. Names are COCONUT's (CDK style: "2-furyl", "vinyl",
"tetrahydropyran", "chromen"), lower-cased before matching. Order matters: more specific
ring systems come before the rings they contain (isoquinoline before quinoline before
pyridine; flavone before chromene before benzene).
"""

import re
from typing import Final

_AR: Final = r"\([^()]{0,60}phenyl\)"  # a substituted phenyl group in parentheses

RULES: Final[tuple[tuple[str, str], ...]] = (
    ("Purine nucleosides", r"purin.*(tetrahydrofuran|oxolan)|(tetrahydrofuran|oxolan).*purin"
                           r"|adenosin|guanosin|inosin"),
    ("Pteridines and derivatives", r"pteridin|pterin"),
    ("Imidazopyrimidines", r"purin|imidazo\[[\d,]+-[a-z]\]pyrimidin|xanthin"),
    ("Sphingolipids", r"sphing|ceramid|2-amino\w*(dec|cos)\w*-1,3-diol"
                      r"|1-\(hydroxymethyl\)\w*(dec|cos)"),
    ("Steroids and steroid derivatives", r"cyclopenta\[a\]phenanthren|spirost|cholan"
                                         r"|\b(estr|androst|pregn|cholest|ergost|stigmast)a-"),
    ("Isoflavonoids", rf"isoflav|pterocarp|coumestan|rotenon|chromeno\[3,4-b\]"
                      rf"|(?=.*\b3-{_AR})(?=.*chrom)|3-phenylchrom"),
    ("Flavonoids", rf"flav|(?=.*\b2-{_AR})(?=.*chrom)|2-phenylchrom|chromenylium|catechin"),
    ("Coumarins and derivatives", r"chromen-2-one|coumarin"),
    ("Benzopyrans", r"chromen|chroman|benzopyran"),
    ("Benzodioxoles", r"benzodioxol"),
    ("Benzofurans", r"benzofuran|benzo\[b\]furan"),
    ("Isoquinolines and derivatives", r"isoquinolin|aporphin|berberin"),
    ("Quinolines and derivatives", r"quinolin|acridin"),
    ("Diazanaphthalenes", r"quinazolin|quinoxalin|cinnolin|phthalazin|naphthyridin"),
    ("Indoles and derivatives", r"indol(?!iz)|carbazol|carbolin"),
    ("Phenanthrenes and derivatives", r"phenanthren"),
    ("Anthracenes", r"anthracen|anthraquinon|anthron"),
    ("Naphthalenes", r"naphthalen|naphthol|naphthoquinon"),
    ("Organic sulfuric acids and derivatives", r"sulfooxy|hydrogen sulfate|sulfamic"),
    ("Piperidines", r"piperidin"),
    ("Pyridines and derivatives", r"pyridin|nicotin"),
    ("Azoles", r"imidazol|pyrazol|oxazol|thiazol|triazol|tetrazol|oxadiazol|thiadiazol"
               r"|pyrrol(?!idin|izin)"),
    ("Glycerolipids", r"propane-1,2,3-tri|glycer|2,3-dihydroxypropyl"
                      r"|1-\(hydroxymethyl\)ethyl\]|oyloxy\w*-propyl\]|oyloxypropyl"
                      r"|1-\(hydroxymethyl\)-2-.*oxy-ethyl\]|-2-.*oyl\]?oxy-propyl\]"),
    ("Linear 1,3-diarylpropanoids", rf"chalcon|1,3-bis{_AR}prop|1,3-diphenylprop"
                                    rf"|1-(\[[^]]*phenyl\]|{_AR})-3-(\(?[^()]{{0,60}}phenyl\)?)-?prop"
                                    rf"|3-(\[[^]]*phenyl\]|{_AR})-1-(\(?[^()]{{0,60}}phenyl\)?)-?prop"
                                    rf"|3-{_AR}propyl\]"),
    ("Stilbenes", rf"stilben|bibenzyl|2-{_AR}vinyl|2-phenylvinyl|1,2-bis{_AR}|1,2-diphenyl"
                  rf"|2-{_AR}ethyl\]|2-phenylethyl\)|1-{_AR}-2-(\[[^]]*phenyl\]|{_AR})eth"),
    ("Phenylpropanoic acids", r"phenyl\)?-?propanoic acid|phenylpropanoic"),
    ("Prenol lipids", r"3,7-dimethylocta|2,6,10-trimethyl|3,7,11-trimethyl|picen|azulen"
                      r"|trimethylcyclohex|prenyl|geranyl|farnesyl|ionon|caroten|retin"
                      r"|decalin|isopropenyl"),
    ("Fatty Acyls", r"(dec|cos)\w*(an|en|yn)(oic acid|oate|amide|al\b|ol\b)"
                    r"|(dec|cos)\w*yl (acetate|\w+anoate)|icosa|docosa"),
    ("Phenols", r"phenol|benzene-[\d,]+-(di|tri|tetr)?ol|hydroxyphenyl|hydroxy-phenyl"),
    ("Organooxygen compounds", r"tetrahydropyran-[\d,]+-(tri|tetr)ol|pyranos|furanos"
                               r"|glucos|galactos|-ose\b|oxane"),
    ("Carboxylic acids and derivatives", r"\bacid\b|amino|amide|-oate\b|oate\b"),
    ("Benzene and substituted derivatives", r"benz|phenyl|toluen|anilin"),
)  # fmt: skip

_COMPILED: Final = tuple((cls, re.compile(p)) for cls, p in RULES)


def predict(iupac: str) -> str | None:
    """Class of the first matching rule, or None if no rule matches."""
    name = (iupac or "").lower()
    for cls, rx in _COMPILED:
        if rx.search(name):
            return cls
    return None
