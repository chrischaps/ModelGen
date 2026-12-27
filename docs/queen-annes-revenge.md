# Queen Anne's Revenge

A French ship, probably built about 1710, called *La Concorde*. Blackbeard took her in November 1717
and lost her on the bar at Beaufort, North Carolina, in June 1718. No plan or picture of her made by
anyone who saw her is known, so this is a **reconstruction**. This page says which parts of it were
measured, which were reasoned out, and which were made up.

Before she was a pirate ship she was a slave ship. On the voyage that ended with her capture she had
taken 516 captive Africans aboard. The space between decks, where the lower guns stand in this
model, is where people were held, in this model under beams at five and a half French feet. A game that takes a
player down that ladder should know it. Nothing in the model depicts it, and nothing here should be
taken to mean it didn't happen.

## Build her

```powershell
.\tools\run_blender.ps1 scripts\generate_queen_annes_revenge.py                # about half a minute
.\tools\run_blender.ps1 scripts\generate_queen_annes_revenge.py -- --clashes   # move everything; say what hits what
python tools\flint_lab.py queenannesrevenge --walk --sea 0                      # go aboard: WASD, mouse, E, C to climb, T, V
python tools\flint_lab.py queenannesrevenge --sea 0 --yaw 50
python tools\flint_lab.py queenannesrevenge --sea 0 --do MainBraces=port_tack,ForeSheets=furled,Colours=White
python tools\flint_lab.py queenannesrevenge --settle 5 --drop                   # does each deck hold a ball up?
```

| | |
|---|---|
| `queenannesrevenge.glb` | 194 parts and 29 ropes, 124,766 triangles in 199 draws, one 2048 sheet |
| `queenannesrevenge_far.glb` | one mesh, one draw, for beyond 450 m; always under full sail |
| `queenannesrevenge_collision.glb` | what a body stands on: decks, sides, ladders, walls |
| `queenannesrevenge.parts.toml` | what moves, how far, what it is called, and what a player is told |
| `queenannesrevenge.rhai` | works all of it in Flint; the same script for any model of moving parts |
| `queenannesrevenge.prefab.toml` | the four together, with the stern lantern's light |

In Flint at 1920 x 1080 a frame with the whole ship in it took 1.2 ms of GPU time on an RTX 5070
laptop, 0.24 ms of it drawing her. Slower machines have not been tried.

## Work her

Near a part with a prompt, the `interact` action takes it to its next state. From a script:

```rhai
fire_event_data("part_set", #{ part: "Whipstaff", to: "to_port" });
fire_event_data("part_set", #{ part: "GunUpper1_S", to: "run_in", seconds: 0.2 });   // it has fired
fire_event_data("part_set", #{ part: "GunUpper1_SBarrel", to: 3.5 });                 // or a number, in its limits
```

`of: "<entity>"` picks a ship when there are several. It answers with `part_moves`, `part_there` and
`part_refused` (`#{ of, part, state, because }`), for sounds and for rules.

| Part | States | |
|---|---|---|
| `Whipstaff` | amidships, to_starboard, to_port | the rudder and tiller follow it, to about 15 degrees |
| `GunUpper1_S` ... `GunLower4_P`, `GunChase_S` / `_P` | run_out, run_in | `...Barrel` is level, raised, dipped; has a `muzzle` point |
| `LidUpper1_S` ... | open, shut | won't shut until its gun is run in |
| `Swivel1_S` ... `Swivel5_P` | abeam, ahead, astern | ten; one is bronze |
| `MainBraces`, `ForeBraces`, `MizzenBraces` | square, port_tack, starboard_tack | the yards of a mast turn together |
| `MainSheets`, `ForeSheets`, `MizzenSheets`, `HeadSheets` | set, furled | |
| `ColoursStation` | Black, White, Struck | black flag, French merchant white, none |
| `AnchorStation_S` / `_P` | catted, let_go | the cable follows the anchor down |
| `Capstan`, `CapstanBars` | stopped, round; Stowed, Shipped | |
| `MainGrating`, `ForeGrating` | shut, open | shut, they carry weight |
| `CabinDoor`, `SteerageDoor_S` ..., `CastleDoor_S` ... | shut, open | solid either way |
| `Bell`, `PumpBrake_S` / `_P`, `ChestLid`, `SternLantern` | | |

The manifest also has `ways` (the foot and head of every ladder and of the shrouds, for climbing, and a `step` on
the deck where the foot is outside the rail) and
`points` on the hull (waist, quarterdeck, forecastle, great cabin, steerage, between decks, hold), for
putting people.

## What is known, and what is not

| | In the model | From |
|---|---|---|
| Length, breadth | 90 x 25 French feet (29.24 x 8.12 m) over the frames | reasoned: Moore works a 200 to 300 ton ship out from Morineau's rules, at 84 to 96 ft by 24 to 27 |
| Keel | 76 feet | the same |
| Between decks | 5½ feet high | borrowed: it is the height given for the great cabin of *Jules César*, a very like ship (Nantes, 1706). Hers is not recorded |
| Planks | 25 to 35 cm wide, white oak | measured on the wreck |
| Pine sheathing below water | yes | found on the wreck |
| Anchors | bowers of about 4 m | shanks of 3.45, 3.96 and 4.14 m on the wreck |
| Guns | 20 four-pounders above, 8 six-pounders below, 2 stern chasers, 10 swivels | **forty** is from 1718; thirty have been found, half-pounders to six-pounders, English and Swedish. Where each stood is our arrangement, after *Jules César* |
| Bronze gun | one swivel | a bronze signal gun was found |
| Draught marks | VI on the sternpost | found, in French feet |
| Masts and yards | main mast three times the breadth, and so on down | a rule of the time (*Vade Mecum*, 1707), not her own |
| Lateen mizzen, topgallants, no royals | yes | usual in French frigates of the time |
| Whipstaff | yes | likely; none was found |
| Black flag | skull and crossbones | a newspaper of June 1718 says "Deaths Heads". The horned skeleton with a spear is a modern attribution, so it isn't here |
| Head | a scroll, no figurehead | no figurehead is recorded |
| Sun on the taffrail, colours of the paint | | **invented** |

Sources: David Moore, *Blackbeard's Queen Anne's Revenge* (Tributaries, North Carolina Maritime History
Council, 2001); Jacques Ducoin's report on *La Concorde* and *Jules César* for the QAR project; the
project's artefact pages at qaronline.org; the *Boston News-Letter*, 16 June 1718. The figures here are
from reading those, and are worth checking against them before anyone relies on them for anything but a game.

## How it is made

- `modelgen/timber.py`: `Wright` cuts boards, bars, spars and turned things from a sheet at true size.
- `modelgen/shipyard/`: `Lines` (a table of offsets) and `Hull` (planking, ports, decks, bulkheads, all on
  named lines), then `rig`, `guns`, `fittings` and `sheet`. Another ship is another table and another spec.
- `modelgen/moving.py`: `Assembly`, for anything with parts that move. Nothing in it knows about ships.
- `modelgen/generators/queen_annes_revenge.py`: her own measurements, and what goes where.

## Limits

- **The sea is drawn inside the hold** wherever her floor is below it (chrischaps/Flint#2445).
- Parts get their colliders and prompts from the script when the model has loaded, so tools that read
  the scene without playing it don't see them (#2444).
- The script also hands the draw distance down to every part (#2446). Between 450 and 515 m from her both
  the near and far meshes are drawn.
- **Nobody can walk on her while she moves.** Flint's walker sticks to a kinematic floor (#2447), so the prefab
  makes her `static`: right at anchor. To sail her set `body_type = "kinematic"`, and wait for #2447 to walk about.
  Her doors, hatches, guns and capstan are switched to kinematic by the script only while they move.
- Her ladders are steeper than Flint's walker will climb. `ways` in the manifest says where each begins and ends;
  `scripts/flint/aboard.rhai` shows one way to use it.
- Square sails are set or furled, with nothing between. The stays pass a little way through them.
- The far mesh is always under full sail, whatever the near one is doing.
