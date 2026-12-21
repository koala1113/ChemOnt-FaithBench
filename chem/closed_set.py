"""The closed label set of the benchmark (paper §4.4): 32 ChemOnt classes.

This module only fixes which classes are in the benchmark; their superclasses come from the
ChemOnt hierarchy (llm/schema.py).
"""

from typing import Final

CLOSED_CLASSES: Final[tuple[str, ...]] = (
    # Benzenoids
    "Benzene and substituted derivatives",
    "Phenols",
    "Naphthalenes",
    "Anthracenes",
    "Phenanthrenes and derivatives",
    # Organic acids and derivatives
    "Carboxylic acids and derivatives",
    "Organic sulfuric acids and derivatives",
    # Lipids and lipid-like molecules
    "Fatty Acyls",
    "Glycerolipids",
    "Sphingolipids",
    "Steroids and steroid derivatives",
    "Prenol lipids",
    # Organic oxygen compounds
    "Organooxygen compounds",
    # Nucleosides, nucleotides, and analogues
    "Purine nucleosides",
    # Phenylpropanoids and polyketides
    "Flavonoids",
    "Isoflavonoids",
    "Coumarins and derivatives",
    "Stilbenes",
    "Phenylpropanoic acids",
    "Linear 1,3-diarylpropanoids",
    # Organoheterocyclic compounds
    "Indoles and derivatives",
    "Quinolines and derivatives",
    "Isoquinolines and derivatives",
    "Pyridines and derivatives",
    "Piperidines",
    "Imidazopyrimidines",
    "Azoles",
    "Diazanaphthalenes",
    "Benzopyrans",
    "Benzofurans",
    "Benzodioxoles",
    "Pteridines and derivatives",
)
