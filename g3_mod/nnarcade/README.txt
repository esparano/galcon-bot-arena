Galcon vs Neural Net (Galcon Playtest / Galcon 3 mod)
=====================================================

Open: on the sign-in screen tap the diskette and pick this folder
(g3mods/nnarcade), or run  galcon.exe -mod <path>/g3mods/nnarcade
The whole g3mods folder is the mod's module (vex.mod at its root); it is a copy
of the game's mods folder (v0.0.49-139) plus nn/, classic/ and nnarcade/.

The menu: GALCON plays a match between the sides chosen in the BLUE and RED
rows (the example arcade's NIBBLES is no longer on the menu).
- BLUE: YOU, NEURAL NET, WAFFLE, SPARKY or SPARKY+ (default YOU).
- RED: NEURAL NET, WAFFLE, SPARKY or SPARKY+ (default NEURAL NET).
When blue is a bot you only watch (both sides' ship counts show). Each match
shows the map for COUNTDOWN seconds (GET READY 3-2-1) before the clock starts:
the planets ignore the pointer (FlagNoHover) and the bots wait; any send that
still gets through is taken back (cancelFleets). The lock lifts 0.25 s before
the clock starts, so a click can land right at the start. Production already
runs during it, for both sides.

Waffle and Sparky (classic/) are the two classic scripted Galcon 2 bots that
the network is trained and measured against: VEX ports of the C++ versions in
data/bots/sim/bots.hpp, which follow the original Lua line for line (minus the
live sandbox's instruction-budget cutoffs). They decide four times a second,
like the net. The ports make the same command as the C++ on every one of 1,480
recorded decisions (6 Waffle-vs-Sparky games: classictest/, run.sh; boards
from data/bots/sim/bot_fixture.exe). In the simulator the previous net (main6) wins
94% against Waffle and 98% against Sparky on symmetric maps (79% / 91% on
classic maps),
and Waffle beats Sparky 80-85% of the time.

SPARKY+ is native Sparky: the original v1.6 (data/bots/sparkyn.lua) issuing
every send and redirect of its turn every 0.2 s with exact ship counts, as it
did in Galcon 2. SPARKY is the version restricted to one command per 0.25 s
(like the net and Waffle), which is what the net trains and is measured
against. classic/sparkyn.vex matches its C++ port (galbots::act_sparky_native)
command for command on 6 recorded games (classictest_n/). In the simulator
SPARKY+ beats SPARKY ~75%, loses to Waffle ~65%, and the previous net (main6) wins 92%
against it on symmetric maps and 84% on classic maps.

Options (rows under the menu tiles; they take effect when you press GALCON
and stay set until the game closes):
- SYMMETRIC MAPS: checkbox, on by default; off deals Galcon 2's classic maps.
- FRENZY: checkbox (right of the red choices), off by default: Galcon 2's
  frenzy mode. No neutrals and no homes: every planet starts owned, half
  each, with its cost (COST MIN-MAX) as ships; symmetric maps deal mirrored
  pairs (a random side gets each), classic maps deal one planet to each side
  per draw at independent spots. The net never trained on it; native Sparky
  (SPARKY+) beat it 3 of 3 at 100 planets in the self-test, as expected from
  its speed. BLUE HOME / RED HOME do nothing in frenzy.
- SHOW ENEMY SHIPS: checkbox, off by default; on shows the ship counts on
  red's planets (the bots always see yours). Watching always shows both
  sides' counts (galcon.FlagRevealShips on the bots' users).
- PLANETS: slider, 4-100 in steps of 2, default 28; every map has that many
  (the cap was 200, Galcon 2's /huge preset, until 2026-11-27: at 200 some
  planets did not draw correctly and the game ran slowly). The net trained on 8-32 (and up to 64 in
  league round 5); in the simulator main6's score vs Waffle falls from 91% at
  24-32 planets to 81% at 56-64 (symmetric maps; 74% to 59% on classic). A net decision at 200 planets is ~55 ms of
  VEX work (5 ms at 28), spread over up to 5 frames (nn.StageCost,
  MoveBudget); the game kept real time with it. Sparky's one-time setup at
  200 planets is ~0.35 s, a single hitch at the clock start.
- MINUTES, 0 = OFF: the time limit, slider 0-5, default 3. The clock counts
  down, and at 0:00 the side with more production wins (equal is a draw), as
  in training. At 0 there is no limit: play to elimination, the clock counts
  up. Best times count only eliminations of the neural net by you.
- SPEED: 0.5X, 1X, 1.5X, 2X, 3X or 4X, default 1X (the room's /simspeed). The clock, the
  time limit and the bots' four decisions a second all run in game time, so
  a faster game is the same game sooner. Fleet physics can differ slightly
  at high speed where fleets squeeze between planets.
- COUNTDOWN: slider 0-5 s, default 3: how long the map shows first.
- NN APM: a handicap, 30-480 moves per minute, default 240 (4 a second, as
  trained). The net still looks every 0.25 s, but after a move it waits
  60/APM s before the next. Uncapped it moves only ~70-110 times a minute, so
  120 costs little; in the simulator main4 scores vs Waffle (w3z maps) 96% at
  240, 89% at 120, 58% at 60, 29% at 30. Above 240 it looks every 60/APM s,
  which it never trained for (untested). Handicapped games (APM below 240 or
  unequal homes) don't count for the best time.
- Map generator (second column): PROD MIN / PROD MAX, the neutrals'
  production range (5-200, default 15-100); COST MIN / COST MAX, their
  garrisons (0-100, default 0-50); a MIN set above its MAX swaps with it.
  BLUE HOME / RED HOME, each home's starting ships (0-300, default 100;
  homes always have production 100): unequal values are a handicap. The defaults are the maps the net trained on; other
  values are new ground for the net and for the classic bots. Recordings store them ("gen").
- Map shape, percent of the training maps (100 = as trained; the net has
  only seen 100):
  SPACING %: 0-300, the clear space kept between planet edges (17.4 units at
  100; symmetric maps only, classic maps use Galcon 2's planets_settle).
  MAP SIZE %: 50-200, scales the field's width and height (all distances).
  WIDE %: 25-400, stretches the field sideways at the same area (400 = twice
  as wide and half as tall; 25 = the reverse).
  COST BY PRODUCTION: checkbox, off by default; on scales each neutral's
  garrison by its production / the middle of PROD MIN-MAX, so big planets
  cost more (COST MIN-MAX is then the range for a middle-production planet).
- OPENING NET: checkbox, on by default. On: a second net, trained only on
  the opening, plays the net's first 10 seconds of each match and the main
  net takes over from there (see "The bot"). Off: the main net plays the
  whole match. Each recording stores which it was (the last number of "gen").
  A crowded setting (high spacing on a small map) deals fewer planets than
  PLANETS asks for, when no room is left: e.g. 28 asked, 18 dealt at size 50%,
  6 at size 50% with spacing 300%.
The menu's controls send nothing themselves; their values arrive as a form
with the play button's message ("sym=1&ships=&planets=28&limit=3&speed=1&
countdown=3&prodmin=15&prodmax=100&costmin=0&costmax=50&homeships=100&
redhome=100&apm=240&spacing=100&size=100&wide=100&costprod=&blue=you&red=net"; an unchecked box sends an empty value).

Net plays: in a match you play, the pause menu's NET PLAYS hands your side to
a second copy of the net for the rest of the match (your own commands still
work). Use it when you think you are winning, to see whether the net can
convert your position. The recording notes when you pressed it, and the
match does not count for the best time.

Recordings: every match you play (not the ones you watch) is saved
in local.sqlite next to nnarcade.vex (table nn_recordings): the map at the
clock start, every send and redirect by either side, the board every 2 s, and
the result, and who played red ("opponent": net, waffle or sparky). To send your games, close the game and send local.sqlite (plus
local.sqlite-wal and -shm if present). data/bots/rl/recordings.py lists and
exports them and replays a recorded map in the trainer's simulator
(genv.load_map, galcon_env_c3.dll). Source: nnarcade/record.vex.

The bot
- nn/ holds two networks of the same shape (d96, 4 heads, 2 layers, int8
  with per-4x4 block scales, 38 token features: the 32 of the previous net
  plus six "reach" columns, the ships each side could land on a fleet's
  target in time):
  - the main net, reach6 (nn/nnw.vex): trained in the replica simulator with
    per-unit fleet physics, on symmetric and classic maps, against a league
    of exploiter nets (nets trained only to beat it);
  - the opening net, opl1 (nn/nnw2.vex): the same net trained further on the
    first ~10 seconds only (the main net played both sides afterwards, so
    only the opening decided the result), against the main net's own
    opening, two openings trained to beat it, and recorded human openings.
    It expands more and sends less at the enemy home early.
  With OPENING NET on, the opening net decides until 10 s of match time
  (nn.SwapT) and the main net from then on (nn.NetFor, nn.Use; the swap is
  between moves). Both hold only when at least 50% sure (nn.MarginHold).
- Sim strength of the two together (300 mirrored pairs, symmetric / classic
  maps): 91% / 81% vs Waffle, 95% / 88% vs Sparky+, 67% / 57% vs the previous
  net main6. The main net alone scores about 59% / 53% vs main6; an opening
  trained only to beat the main net's opening (not shipped) gained 12 / 9
  points over it, this more rounded one 10 / 5.
  int8 export: 97.9% (main) and 97.7% (opening) of decisions identical to
  the fp32 nets; VEX parity 30/30 for each (worst logit diff 0.009 / 0.029);
  featuriser parity on 42 sim states exact on the reach columns.
- Four decisions per second; one command each (target, percent, planets and
  fleets to send/redirect). The forward pass (nn/nn.vex) runs on the VM's
  neural-net builtins (matmul, softmax, layernorm, erf; golite v0.0.134, game
  build v0.0.51 or later: the mod now reads the clock with millis()): ~6-9 ms per move on a desktop, against 30-50 ms
  for the earlier mat4 version, so a move runs in one frame. The staged
  interface (nn.Start / nn.Advance) is kept with a single stage. Parity with
  PyTorch is unchanged (30/30 target, selection and percent; worst logit diff
  0.010). One move at a time; the
  two nets of WATCH NN VS NN take turns.
- Maps: SYMMETRIC is the point-symmetric generator the net trained on
  (rl/galcon_env.cpp w3z_map): field sqrt(n) * (120 x 57.5), homes opposite on
  the field's ellipse, neutrals in mirrored pairs (production 15-100, 0-50
  ships), with 17.4 units between planet edges (training used 8, less than a
  ship's 12, which strands ships). CLASSIC is Galcon 2's generator
  (data/mod_classic.lua): field 640 x 480 scaled by sqrt(n / 25), homes on the
  ellipse 50 in from the edge, neutrals random, then galcon.Settle (= Galcon
  2's planets_settle); not symmetric. Both use Galcon 2 planet radii
  ((production + 70) * 12 / 85), as in training.

Engine rules measured in this build (g3mods/probe): fleet speed 40 and
production 0.02 per production per second in game time (the game clock runs
1.034x wall time), fleets spawn at the planet edge and land over the same
spread as the simulator; a fleet's Radius is fleet_r. A side is out when it has
no planets and no fleets (Galcon 2's rule; the example ended on planets only).

Self-test: set Auto = true in nnarcade.vex; the example bot then plays the
player's side (or AutoWatch = true: net vs net), games restart
automatically, results and each map's smallest gap print to stdout. Run it
under a timeout and kill galcon.exe after: /exit does not end the process.
Parity: ./vexigo run parity (both networks, fixture from export_vex.py
--parity) and ./vexigo run parity2 (featuriser on raw sim states,
rl/vex_fixture4.py). vexigo.exe here is the game's own (mods/vexigo.exe,
v0.0.51), which has the neural-net builtins.
Rebuild weights: rl/export_vex.py runs/<main>/last.pt --open
runs/<opening>/last.pt --swap 10 --out g3mods/nn --parity g3mods/parity
(without --open it writes a one-net build: nnw2.vex becomes a stub and the
OPENING NET box disappears). Zip: rl/build_mod_zip.py.
