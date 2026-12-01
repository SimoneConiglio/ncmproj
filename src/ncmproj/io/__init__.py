"""Solver deck input / output (independent Nastran / OptiStruct parser and writer).

fields      bulk-data field reader (free / small / large field, continuations, ID lists)
coords      CORD2R / CORD2C / CORD2S coordinate systems
cards       element and face tables, MPC cards
optistruct  OptiStruct SET / SURF resolution
model       BulkModel, read_deck, interface extraction
writers     MPC* / RBE3* cards
convert     BCONECT / TIE -> MPC conversion (ConversionResult)
"""
from .convert import ConversionResult, replace_bconect, replace_tie
from .model import BulkModel, read_deck
from .writers import write_mpc, write_rbe3

__all__ = ["BulkModel", "ConversionResult", "read_deck", "write_mpc", "write_rbe3", "replace_bconect", "replace_tie"]
