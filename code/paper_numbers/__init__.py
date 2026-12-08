"""Generators for paper/numbers_inv.tex (numbers from the negative-control investigations).

Each module defines  macros(R, D) -> dict[str, str]  where R = results/investigations and D = data/, and returns
{macro name: LaTeX value}. code/19_paper_numbers_inv.py merges them and writes paper/numbers_inv.tex.
"""
