"""Nastran / OptiStruct bulk data: reading, interface extraction, MPC writing.

Reading
-------
* formats: free field (commas), small field (8 chars), large field (``*``,
  16 chars), continuations (``+``/``*``/blank first field, or free-field
  trailing lines), ``$`` comments, ``INCLUDE``, Nastran reals (``1.-3``);
* cards: GRID (with CORD2R / CORD2C / CORD2S, nested), CQUAD4/CQUADR/CQUAD8,
  CTRIA3/CTRIAR/CTRIA6, CBAR/CBEAM/CROD/CONROD, CHEXA, CTETRA, CPENTA, CPYRAM,
  PSHELL/PCOMP/PCOMPG/PSOLID/PBAR/PBARL/PBEAM/PBEAML/PROD, SET1, SET3,
  BSURF, BCPROP, BCBODY, BCONECT, BCONPRG, MPC; OptiStruct SET, SURF, TIE;
  unknown cards are kept verbatim. Decks without CEND (OptiStruct) take the
  lines before BEGIN BULK as case control.

Interfaces (``BulkModel``)
--------------------------
``surface(...)``  2D: shell mid-surfaces, or solid free faces;
``edges(...)``    1D: beam/rod lines or shell free edges;
``nodes(...)``    0D: node sets;
selection by element IDs, property IDs, SET ids or BCBODY ids.

Writing
-------
``write_mpc`` (large-field MPC*, full precision) and ``write_rbe3``;
``replace_bconect`` turns every glued ``BCONECT`` of an MSC Nastran deck into
MPCs computed with any strategy / correction, comments the BCONECT cards and
``BCONTACT`` requests out and adds ``MPC = sid`` to the case control; ``replace_tie`` does the same for the
OptiStruct TIE cards.
Translations (1-3) are tied by the operator Π; where both sides carry
rotational DOFs (shells, beams), rotations (4-6) are tied independently by the node
operator without the moment correction. ``write_rbe3`` remains for compatibility.
This module is a facade: the implementation lives in :mod:`ncmproj.io.fields`,
:mod:`~ncmproj.io.coords`, :mod:`~ncmproj.io.cards`, :mod:`~ncmproj.io.optistruct`,
:mod:`~ncmproj.io.model`, :mod:`~ncmproj.io.writers` and :mod:`~ncmproj.io.convert`.
"""
from .cards import BEAMS, PROPS, SHELLS, SOLID_FACES, SOLIDS, parse_mpc
from .convert import ConversionResult, replace_bconect, replace_tie
from .coords import CoordinateSystem
from .fields import expand_ids, free_fields, logical_cards, nastran_float, parse_int, split_fixed
from .model import BulkModel, read_deck
from .optistruct import OptiStructSets, slave_has_rotations
from .writers import write_mpc, write_rbe3

__all__ = ["BulkModel", "ConversionResult", "CoordinateSystem", "OptiStructSets", "read_deck", "write_mpc",
           "write_rbe3", "replace_bconect", "replace_tie", "slave_has_rotations", "expand_ids", "free_fields",
           "logical_cards", "nastran_float", "parse_int", "split_fixed", "parse_mpc", "SHELLS", "BEAMS",
           "SOLIDS", "PROPS", "SOLID_FACES"]
