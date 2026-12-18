Galcon Bot Arena — Neural Net Arcade (Galcon Playtest / Galcon 3 mod)
=====================================================================

Standalone Pure-VEX Neural Nets (no external bridge required):
- WAFFLENN CE1B   : WaffleNN ce1b (expert iteration, TF=73/GF=33, D=96, 2L, 322K; ~2241 Elo on 20p, ~2830 on 48p).
- GZ 1.0 PURE     : GalconZero v1.0.0 (pure self-play, iter 388,800 + MCTS200 distill) 0-sim raw policy (~2-4 ms/move; ~2248 Elo on 20p).
- GZ 1.0 50MS     : GalconZero v1.0.0 14-sim Sampled Gumbel MCTS (K=4, m=4, c_scale=0.5, ~45-60 ms/move; ~2435 Elo on 20p).
- GZ 1.0 MCTS50   : GalconZero v1.0.0 50-sim Sampled Gumbel MCTS (K=8, m=8, c_scale=1.0, ~180-220 ms/move; #1 on 16p [2174], 20p [2638], 26p [2760]).
- GZ 0.8W PURE    : GalconZero v0.8.0-waffle (WaffleNN-boot, iter 257,300 + MCTS200 distill) 0-sim raw policy (~2-4 ms/move; ~2278 Elo on 20p).
- GZ 0.8W 50MS    : GalconZero v0.8.0-waffle 14-sim Sampled Gumbel MCTS (K=4, m=4, c_scale=0.5, ~45-62 ms/move; ~2387 Elo on 20p).
- GZ 0.8W MCTS50  : GalconZero v0.8.0-waffle 50-sim Sampled Gumbel MCTS (K=8, m=8, c_scale=1.0, ~180-220 ms/move; #1 on 6p [1557] & 48p [2909], #2 on 20p [2488]).
- HYDRA 8.7D PURE : AClaybrook Gen 8.7d Soup3 Pure / Hydra (7ceeeb0, 6L/128d 1.38M, <=32 planets, ~25-54 ms/move; ~2230 Elo on 20p).
- HYDRA 8.7D BEAM : AClaybrook Gen 8.7d Soup3 Beam / Hydra Beam (f76fa7f/7ceeeb0, 4-ply reactive beam search, <=32 planets; ~2300 Elo on 20p, ~2581 on 26p).

Classic & Optional SQLite Bridge Bots (run g3_mod/start_bridge.ps1):
- WAFFLE, SPARKY, SPARKY+ (classic heuristics)
- GZ BRIDGE (external Python/C++ GalconZero 1.0.0 MCTS), HIVEMIND, ARENA BOT (any galcon-bot-arena bot, e.g. gz_1.0.0_mcts50, gz_0.8.0_waffle_mcts50, hydra_beam, waffleopt, etc.)

--- Original Upstream nnarcade Notes ---

Galcon vs Neural Net (Galcon Playtest / Galcon 3 mod)
=====================================================

Open: on the sign-in screen tap the diskette and pick this folder
(g3mods/nnarcade), or run  galcon.exe -mod <path>/g3mods/nnarcade
The whole g3mods folder is the mod's module (vex.mod at its root); it is a copy
of the game's mods folder (v0.0.49-139) plus nn/, classic/ and nnarcade/.

The menu (since 2026-12-08) has two tabs, PLAYERS and MAP, under the title,
and PLAY among the screen's actions at the bottom of both (the example
arcade's NIBBLES is no longer on the menu). PLAY plays a match between the
sides chosen on the PLAYERS tab, by the clock and rules set under them, on
the map set on MAP. What is set on one tab stays set when the other is
opened; the menu comes back on the tab it was left on. (For a few hours
that day the clock and rules had a third tab, GAME; they are on PLAYERS
because they change together with the sides: watching two bots usually
means SHOW ENEMY SHIPS on and COUNTDOWN 0.)
PLAYERS has a panel a side, BLUE and RED, each with that side's player (you
and the nets in the left column, the classic bots in the right) and the
side's own two settings, its APM and its HOME ships:
- BLUE: YOU, NEURAL NET, LIMITED NET, NO-COUNTS NET, WAFFLE, SPARKY or
  SPARKY+ (default YOU); BLUE APM; BLUE HOME.
- RED: NEURAL NET, LIMITED NET, NO-COUNTS NET, WAFFLE, SPARKY or SPARKY+
  (default NEURAL NET); RED APM; RED HOME.
Under them are two low panels for how the match runs, without headings:
MINUTES and SPEED % on the left; COUNTDOWN and, in one row, the check boxes
FRENZY and SHOW ENEMY SHIPS on the right. Last come the two lines that say
what the limited and the no-counts net cannot do, and your best time once
there is one.
MAP has two panels: PLANETS (PLANETS, PROD MIN / MAX, COST MIN / MAX, COST BY
PRODUCTION) and LAYOUT (SYMMETRIC MAPS, SPACING %, MAP SIZE %, WIDE %).
Several controls say more when the pointer rests on them.
When blue is a bot you only watch (both sides' ship counts show). Each side's
choice is its own, so any bot can be watched against any other, the limited
or the no-counts net against the full one included. Each match
shows the map for COUNTDOWN seconds (GET READY 3-2-1) before the clock starts:
the bots wait, and you can already press on a planet of yours, drag to a
target and hold: release once the clock has started and the ships go. A send
released before that is taken back in full (cancelFleets), so nobody gets a
head start. No planet produces during it (both sides' production multipliers
are 0 until the clock starts: holdProduction in nnarcade.vex), so the match
starts on exactly the ships dealt.

LIMITED NET (since 2026-12-08) is a second neural net, tun2, that plays with
tied hands. The menu says it in one line: "LIMITED NET: ONE PLANET PER ORDER,
NO REDIRECTS, NO SENDS PAST ITS OWN PLANETS" (the longer text shows when the
pointer rests on its name). Exactly:
- one planet per order: a command launches from ONE of its planets (the full
  net sends from any number at once);
- no redirects: it never changes the target of a fleet in flight;
- no sends past its own planets: planet S may send straight to planet T only
  if no other planet of its own, P, is a stepping stone on the way, by
  Waffle's tunnel test: P is nearer to S than T is, nearer to T than S is,
  and the way round through P, less P's diameter, is shorter than the
  straight line (d(S,P) + d(P,T) - 2 r(P) < d(S,T)). Neutral and enemy
  planets never block. So it moves ships planet to planet; a planet nothing
  of its may send to is not a target for it at all.
It was trained under these rules (starting from im7_ctl, the net that
NEURAL NET now is, for 300 rounds against other nets, itself and the scripted
bots), with an output made for them: after the target, one choice
among the planets that may send there, or "none". The mod checks the rules
twice: when the net chooses (nn/nn.vex fwdHeadsLimited) and again on the
board as it is when the command lands (nn/nnbot.vex applyLimited,
nn.TunnelLegal). In the simulator, under the rules, it scores 78.9% against
Waffle and 88.5% against Sparky+ on symmetric maps (67.1% / 80.6% on classic
maps; 200 mirrored pairs each) and 33% against im5_ctl, which was NEURAL
NET until 2026-12-08 (mixed maps; not measured against im7_ctl): about level
with reach6, the main net of the 2026-11-27 build, playing free. Its int8 weights decide as its fp32 weights do on 98.8% of
decisions and score 78.2% / 90.5% against Waffle / Sparky+ (symmetric maps,
100 pairs). Nothing it trained against knew that it cannot redirect; whether
a player who knows can exploit that is untested. Its side's APM (BLUE APM or
RED APM) applies to it as to the full net. Best times count only wins
against NEURAL NET.

NO-COUNTS NET (since 2026-12-08) is a third neural net, ns1, that plays
without reading ship counts. The menu says it in one line: "NO-COUNTS NET:
READS NO SHIP COUNTS, ONLY BOTH SIDES' TOTALS" (the longer text shows when
the pointer rests on its name). Exactly:
- it does not read how many ships are on any planet or in any fleet, its own
  or the enemy's, nor anything worked out from those numbers (ships on the
  way to a planet, the balance there, what lands within 1 / 3 / 8 s, a
  fleet's size on the screen, what each side could bring to a fleet's
  target in time);
- it does read: who owns each planet, where it is and its production; which
  of its own planets hold at least one ship (it may only send from those);
  where every fleet is and where it is heading, and when the nearest fleet
  of each side lands on each planet; and both sides' total ships, total
  production and planet counts.
Its hands are free: it sends from any number of planets and redirects
fleets, as NEURAL NET does, and it runs through NEURAL NET's code (the same
observation, the same decision and send code). What makes it blind is in the
weights: the 21 input columns above are multiplied by weights that are
exactly zero (checked on the file the mod loads, and by changing every ship
count on real boards: each side's ships moved between its planets and
fleets, neutral garrisons tripled, and every number the net puts out stays
the same, bit for bit, where NEURAL NET's change on every board). It sends
a percentage of whatever is on a planet without knowing how much that is.
It is a new net that never saw a ship count: it first learned by imitating
im7_ctl, then played 300 rounds against other nets, itself and the scripted
bots. In the simulator (fp32 weights) it scores 46.8% against Waffle and
66.3% against Sparky+ on symmetric maps (47.9% / 67.2% on classic maps; 300
games each) and 13.2% / 19.6% against im7_ctl (500 pairs): about level with
Waffle, far below the nets that see counts. Its int8 weights decide as
its fp32 weights do on 94.5% of decisions against Waffle and 97.4% against
Sparky+ (less than the other nets' 98 to 99%) and score 46.7% against
Waffle (fp32 48.9% on the same 300 map pairs, a difference of 1.8 standard
errors) and 68.0% against Sparky+ (fp32 68.0%).
Two things the mod does differently from the simulator matter more for it
than for the other nets, both on purpose and both as for NEURAL NET: once
it has no planet left it makes no more moves (in the simulator it goes on
redirecting its last fleets), and an order whose source is its own target
is skipped (the simulator launches it and the ships land back at once).
Its side's APM (BLUE APM or RED APM) applies to it as to the full net.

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

Options (on the menu's two tabs, named with each; they take effect when
you press PLAY and stay set until the game closes):
- SYMMETRIC MAPS (MAP): checkbox, on by default; off deals Galcon 2's classic
  maps.
- FRENZY (PLAYERS): checkbox, off by default: Galcon 2's
  frenzy mode. No neutrals and no homes: every planet starts owned, half
  each, with its cost (COST MIN-MAX) as ships; symmetric maps deal mirrored
  pairs (a random side gets each), classic maps deal one planet to each side
  per draw at independent spots. The net never trained on it; native Sparky
  (SPARKY+) beat it 3 of 3 at 100 planets in the self-test, as expected from
  its speed. BLUE HOME / RED HOME do nothing in frenzy.
- SHOW ENEMY SHIPS (PLAYERS): checkbox, off by default; on shows the ship counts on
  red's planets (the bots always see yours). Watching always shows both
  sides' counts (galcon.FlagRevealShips on the bots' users).
- PLANETS (MAP): slider, 4-100 in steps of 2, default 28; every map has that many
  (the cap was 200, Galcon 2's /huge preset, until 2026-11-27: at 200 some
  planets did not draw correctly and the game ran slowly). The net trained on 8-32 (and up to 64 in
  league round 5); in the simulator main6's score vs Waffle falls from 91% at
  24-32 planets to 81% at 56-64 (symmetric maps; 74% to 59% on classic). A net decision at 200 planets is ~55 ms of
  VEX work (5 ms at 28), spread over up to 5 frames (nn.StageCost,
  MoveBudget); the game kept real time with it. Sparky's one-time setup at
  200 planets is ~0.35 s, a single hitch at the clock start.
- MINUTES (PLAYERS), 0 = off: the time limit, slider 0-5, default 3. The clock counts
  down, and at 0:00 the side with more production wins (equal is a draw), as
  in training. At 0 there is no limit: play to elimination, the clock counts
  up. Best times count only eliminations of the neural net by you.
- SPEED % (PLAYERS): slider 25-400 in steps of 25, default 100 (the room's /simspeed). The clock, the
  time limit and the bots' four decisions a second all run in game time, so
  a faster game is the same game sooner. Fleet physics can differ slightly
  at high speed where fleets squeeze between planets.
- COUNTDOWN (PLAYERS): slider 0-5 s, default 3: how long the map shows first.
- BLUE APM / RED APM (PLAYERS, one in each side's panel; one slider, NN APM,
  for both sides until 2026-12-08): a handicap for a net on that side, 30-480
  moves per minute, default 240 (4 a second, as trained). The net still looks
  every 0.25 s, but after a move it waits 60/APM s before the next. Uncapped
  it moves only ~70-110 times a minute, so 120 costs little; in the simulator
  main4 scores vs Waffle (w3z maps) 96% at 240, 89% at 120, 58% at 60, 29% at
  30. Above 240 it looks every 60/APM s, which it never trained for
  (untested). Each side's net follows its own side's slider (netInterval,
  blueInterval, redInterval and the wait after a move in tickGalcon), so two
  nets can play each other at different rates: e.g. NEURAL NET at 60 (blue)
  against NEURAL NET at 240 (red), which you watch. Waffle, Sparky, Sparky+
  and you are not limited by it. BLUE APM also sets the rate of the net that
  takes your side over (NET PLAYS). Handicapped games (RED APM other than 240
  or unequal homes) don't count for the best time.
- BLUE HOME / RED HOME (PLAYERS, one in each side's panel): each home's
  starting ships (0-300, default 100; homes always have production 100):
  unequal values are a handicap.
- Map generator (MAP): PROD MIN / PROD MAX, the neutrals'
  production range (5-200, default 15-100); COST MIN / COST MAX, their
  garrisons (0-100, default 0-50); a MIN set above its MAX swaps with it.
  The defaults are the maps the net trained on; other
  values are new ground for the net and for the classic bots. Recordings store them ("gen").
- Map shape (MAP), percent of the training maps (100 = as trained; the net has
  only seen 100):
  SPACING %: 0-300, the clear space kept between planet edges (17.4 units at
  100; symmetric maps only, classic maps use Galcon 2's planets_settle).
  MAP SIZE %: 50-200, scales the field's width and height (all distances).
  WIDE %: 25-400, stretches the field sideways at the same area (400 = twice
  as wide and half as tall; 25 = the reverse).
  COST BY PRODUCTION: checkbox, off by default; on scales each neutral's
  garrison by its production / the middle of PROD MIN-MAX, so big planets
  cost more (COST MIN-MAX is then the range for a middle-production planet).
  A crowded setting (high spacing on a small map) deals fewer planets than
  PLANETS asks for, when no room is left: e.g. 28 asked, 18 dealt at size 50%,
  6 at size 50% with spacing 300%.
The menu's controls send nothing themselves; their values arrive as a form
with PLAY's message ("/galcon"), and a form carries only the controls of the
tab that is showing: from PLAYERS "blue=you&red=net&blueapm=240&redapm=240&
homeships=100&redhome=100&limit=3&speed=100&countdown=3&frenzy=&ships=",
from MAP "planets=28&prodmin=15&prodmax=100&costmin=0&costmax=50&costprod=&
sym=1&spacing=100&size=100&wide=100" (an unchecked box sends
an empty value or nothing; the sides' values are you, net, netlim (the
limited net), netns (the no-counts net), waffle, sparky, sparkyn). The same
form comes with a tab's own message ("/tab-players", "/tab-map":
an action with no argument, which is what makes the game send the form, as
for a button), so the room saves the tab you leave before it draws the one
you open. readOptions reads only what a form carries and keeps the rest: a
missing slider or radio group is not read, and because an unchecked box
looks exactly like a box that is not on the tab, MAP's two boxes are read
only when the form carries "planets" and PLAYERS' two only when it carries
"limit" (sliders always send). The whole-menu form of the builds before the
tabs, with one "apm" for both sides, still reads in full ("apm" sets both
BLUE APM and RED APM).
The screens are laid out by the game's tables (grid.AddTable, as in the
game's mods/guidemo), not on fixed rows: each tab is one page table holding
a Split of two framed panels (side by side on a wide window, stacked on a
tall one); a panel is a plain table of rows, a name on the left and its
slider or check box on the right. A slider takes all the width its panel
has to spare (since 2026-12-09): its column grows, and it carries no
MinWidth, because the game gives a table choice with a MinWidth only that
much of its cell and docks it in the rest (that kept the sliders 64 points
wide in much wider frames). Where room is tight the game itself keeps a
slider at 48 points or more. PLAYERS has a second, low Split under the
sides' (the clock and the rules), which keeps its own height while the sides
take what is spare; its two check boxes share a row, each with its name
after it. Not yet seen in the game at this size: if PLAYERS should not fit a
small window, the notes under the panels are the first thing to shorten.

The pause menu (esc) is the grid library's Menu in its pause palette: RESUME
first; NEW MAP; NET PLAYS and SURRENDER only in a match you play, NET PLAYS
greyed once used; MENU.
- NEW MAP ("/newmap") starts a new match at once on a fresh map with every
  setting as it is: what MENU and then PLAY do, without the menu between.
  The match it replaces is dropped as MENU drops it (no result, no
  recording). It works in a match you play and in one you watch, and during
  the countdown. In the two seconds after a match is decided it does
  nothing, so that match's result and recording are kept; PLAY AGAIN on the
  results deals the new map.
- SURRENDER hands every planet of yours to red, ships and all, and (since
  2026-12-08) takes your fleets in flight off the board. Before, a fleet
  still flying kept you in the match (a side is out only with no planets and
  no fleets) and could land and take a planet back, so the match went on
  until the last of them had landed, or longer. Now you are out on the next
  tick: YOU LOST after two seconds, the recording saved as red's win with
  the time of the surrender, the best time untouched, as for any lost match.
  Red's fleets fly on.

Net plays: in a match you play, the pause menu's NET PLAYS hands your side to
a second copy of the full net (also when red is the limited or the no-counts net) for the rest of the match (your own commands still
work). That net moves at BLUE APM, red's at RED APM. Use it when you think you are winning, to see whether the net can
convert your position. The recording notes when you pressed it, and the
match does not count for the best time.

Recordings: every match you play (not the ones you watch) is saved
in local.sqlite next to nnarcade.vex (table nn_recordings): the map at the
clock start, every send and redirect by either side, the board every 2 s, and
the result, and who played red ("opponent": net, netlim = the limited net,
netns = the no-counts net, waffle, sparky or sparkyn; for a net also "net",
its name: im7_ctl (im5_ctl in recordings made on 2026-12-08 before this
build), tun2 or ns1; and for the limited net "rules": 7 = no redirects + one
planet per order + tunnel only; a field that would be empty or 0 is left
out). The list "gen" holds the map generator's numbers and the handicaps:
its 7th number is RED APM (it was NN APM, the one rate, until 2026-12-08)
and its 14th, new, is BLUE APM, the rate of the net that takes your side
over (recordings without a 14th number: the same as the 7th). To send your games, close the game and send local.sqlite (plus
local.sqlite-wal and -shm if present). data/bots/rl/recordings.py lists and
exports them and replays a recorded map in the trainer's simulator
(genv.load_map, galcon_env_c3.dll). Source: nnarcade/record.vex.

The bot
- nn/ holds three networks of one shape: im7_ctl (nn/nnw.vex), which is
  NEURAL NET, described here; tun2 (nn/nnwtun.vex), which is LIMITED NET; and
  ns1 (nn/nnwns.vex), which is NO-COUNTS NET, both described above.
  nn.StartAs(user, time, nn.PlayerFull, nn.PlayerLimited or
  nn.PlayerNoCounts) picks one per move; nn.Start is the full one, as before.
  Loading: NEURAL NET is unpacked when the room starts, 400 weight blocks a
  tick: 49 ticks, about 0.8 s (a red net's moves before that would be the
  example bot's, as before; the menu and the countdown take longer). The
  other two are unpacked only when a match first seats them (nn.Want, called
  when the match starts; nn.Init goes on every tick), 49 ticks each, which
  the countdown covers; with COUNTDOWN 0 that side's first moves wait for it.
  Unpacking one never disturbs the others' moves (g3mods/nnload). Why on
  demand: with all three unpacked at the start, two headless checks that had
  passed before ended with the runner's "memory limit exceeded" (16 MB), and
  a room that never picks the extra nets should not pay for them. Each
  unpacked net takes about 1.05 MB more of the VM's memory than its packed
  copy.
- im7_ctl (nn/nnw.vex; NEURAL NET since 2026-12-08, im5_ctl before; d96, 4
  heads, 2 layers, 324k
  weights, int8 with per-4x4 block scales, 38 token features: the 32 of the
  older nets plus six "reach" columns, the ships each side could land on a
  fleet's target in time). It plays the whole match; the earlier build's
  second net for the opening and its OPENING NET box are gone (a recording's
  13th "gen" number, which stored that box, is now always 0).
  How it was made: a new net of the same shape first learned to imitate a
  two-net player one step above the earlier build's (those two nets trained
  further, the main one on moves a rollout search confirmed), in the replica
  simulator with per-unit fleet physics on symmetric and classic maps. Then,
  turn after turn: several copies trained on separately in a league, their
  move probabilities were averaged with the parent's, and one new net
  learned to imitate that average. im5_ctl was the third such turn that
  gained; im7_ctl is one more turn from im5_ctl, with the scripted bots and
  older nets back in the league. It holds only when at least 50% sure
  (nn.MarginHold).
- Sim strength (mirrored pairs, symmetric / classic maps): 95.6% / 80.1% vs
  Waffle and 95.4% / 90.1% vs Sparky+ (300 pairs), 75.8% / 59.5% vs the
  2026-11-27 build's two nets, reach6 + opl1 (500 pairs), and against
  im5_ctl 55.0% and 53.4% on symmetric maps, 49.1% and 51.9% on classic maps
  (two runs of 500 pairs): a small step, on symmetric maps only.
  int8 export: 98.25% of decisions identical to the fp32 net (12,429
  decisions). The int8 weights' score against the fp32 net was not measured
  again for im7_ctl; for im5_ctl it was 49.7% / 50.3% (1000 pairs per map),
  no strength lost. int8 is for file size and the VM's memory,
  not speed (the weights are unpacked to floats at load). VEX parity 30/30
  (worst logit diff 0.0055); featuriser parity on 60 sim states exact on the
  reach columns.
- Four decisions per second; one command each (target, percent, planets and
  fleets to send/redirect). The forward pass (nn/nn.vex) runs on the VM's
  neural-net builtins (matmul, softmax, layernorm, erf; golite v0.0.134, game
  build v0.0.51 or later: the mod now reads the clock with millis()). Since the build of 8 December 2026
  (v0.0.53-126) those builtins are SIMD kernels and the route inputs (nn/nnbot.vex, the reach block) run on its
  minplus / argminplus builtins: a whole move is 1 to 2 ms on a duel board, about 5 ms with 32 planets and 64
  fleets (before: 7 to 35 ms), so a move runs in one frame. That build or a later one is required. The staged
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
Parity: ./vexigo run parity (the network, fixture from export_vex.py
--parity) and ./vexigo run parity2 (featuriser on raw sim states,
rl/vex_fixture4.py). The no-counts net: ./vexigo run parityns (fixture from
rl/vex_fixture_ns.py: 130 positions from its own games with the target,
percent and selection of the PyTorch reference and what the simulator did;
the network agrees on 129, the one that differs is a tie within 0.004; and
the leak check, noise in every ship-count input and the same boards with
the ships moved about: 0 outputs changed. The run prints every result and
then ends with "memory limit exceeded", exit code 1: the cause was not found,
the results above that line are complete). ./vexigo run nnload checks the
loading on demand. The limited net: ./vexigo run paritytun (fixture from
rl/vex_fixture_tun.py: 240 positions from its own games under the rules, with
the legality matrix, target, source or "none" and percent of the PyTorch
reference, the simulator's own tunnel test and what the simulator launched;
0 mismatches) and ./vexigo run nntimetun (decision time of the two nets on
the same boards: the limited one is 0.3 to 0.9 ms cheaper, its selection
head runs on the legal sources only). ./vexigo test nnarcade runs the menu
and side tests (sides_test.vex: the limited net keeps its rules in room
play; layout_test.vex: the two tabs, every slider stretching over its
panel's spare width, the pause menu, and the rules of the
game's own screen check that a table screen can break; tabs_test.vex: a
tab's form leaves the other tab's settings alone, each side's net follows
its own APM, the old whole-menu form still reads, NEW MAP deals a fresh map
with the settings kept, SURRENDER leaves no fleet of yours); run it in a copy of the
mod, matches write local.sqlite. The test run has a 16 MB memory budget and
ends close to it with three nets unpacked: a test that runs a net from a new
place on the VM's stack, copies a grid.Choice per loop pass, or builds an
assert message per loop pass can end the run with "memory limit exceeded". vexigo.exe here is the game's own (mods/vexigo.exe,
v0.0.53-126), which has the neural-net and shortest-path builtins. nn.ReachOld = true switches the route inputs
back to the earlier Dijkstra loops; ./vexigo run reachcmp compares the two entry by entry (must print differing 0).
Rebuild weights: rl/export_vex.py runs/<net>/last.pt --out g3mods/nn
--parity g3mods/parity (nnw2.vex is then a stub); the limited net:
rl/export_vex_tun.py runs/tun2/last.pt --main runs/<net>/last.pt --out
g3mods/nn (writes nnwtun.vex; the two nets must have one shape); the
no-counts net: rl/export_vex_ns.py runs/ns1/last.pt --main
runs/<net>/last.pt --out g3mods/nn (writes nnwns.vex and checks that its
ship-count weights are zero). When the default net changes, set FullNet in
nnarcade/record.vex to its name. The nn package can still
hold a second net for the opening (--open runs/<opening>/last.pt --swap 10,
nn.NetFor); the arcade no longer has a menu box for it. Zip: rl/build_mod_zip.py.
