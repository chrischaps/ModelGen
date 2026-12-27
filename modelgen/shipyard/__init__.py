"""Shipyard - what every wooden ship is made of, so that the next one is a spec.

``lines`` is the shape (a table of offsets, as it would have been chalked on a loft floor),
``hull`` the planking, ports and decks laid on it, ``rig`` the masts, yards, ropes and sails,
``guns`` and ``fittings`` what goes aboard, and ``sheet`` the one painted sheet they all wear.

The axes are ModelGen's: +Y ahead, +X to starboard, Z up. A ship's origin is on the
waterline amidships, so a game sets her afloat by putting her at sea level.
"""

PIED = 0.32484          # metres in a French foot, the pied du roi she was built in
