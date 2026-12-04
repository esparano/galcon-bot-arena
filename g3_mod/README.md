# Galcon mods

A mod is a Galcon server room written in VEX, the game's scripting language.
When you open one, the game starts a small server for it on your machine and
joins it, just as it joins the real servers. There is no sign-in: you play as
your account name, or `player`.

This folder is a working mod you can copy and change:

| Folder      | What it is                                                    |
|-------------|---------------------------------------------------------------|
| `hello/`    | The smallest useful room: one screen and a button.           |
| `arcade/`   | A menu: a 1v1 Galcon match against a bot, Nibbles, and Hello. |
| `nibbles/`  | A snake game that runs inside a grid cell and reports its score. |
| `galcon/`   | The game board: items, users, planets, fleets, messages.      |
| `grid/`     | Screens: grids of buttons, labels, inputs, and embeds.        |
| `dev/`      | Input an embed reads: pointer, keys, gamepads, display size.  |
| `planets/`  | Planet styles: the looks the game draws planets with.         |
| `builtin.vex` | Notes on the builtins the game adds (`send`, `recv`, ...). |
| `content.txt` | Which packages players' machines receive (see Embeds).     |
| `docs/`     | The VEX language guide (Markdown and HTML).                   |
| `vexigo`    | The VEX command line: check, test, format, and run files.    |
| `vex.vsix`  | VEX support for VS Code (Extensions: Install from VSIX).      |

## Opening a mod

Copy this folder somewhere you can write to first: a mod saves its data
beside itself, and game updates replace the copy that ships with the game.

- **From the game:** on the sign-in screen, tap the diskette at the top right
  and pick a mod's folder, such as `arcade`.
- **From a terminal:** `galcon -mod path/to/arcade` (the folder, or its
  `.vex` file).

While it runs, saving any `.vex` file in the mod restarts the room with your
changes; if they don't compile, the room keeps running the code that did and
the error goes to the game's console. Press F5 to restart it by hand. Leave through the top-left button;
that stops the mod's server and returns to sign-in.

## How a room works

The room's package has a `main` function the server calls 60 times a second.
Everything the room hears arrives as messages; everything players see is a
message it sends:

```go
package hello

import (
	"galcon"
	"grid"
)

func main() {
	var msg galcon.Message
	for galcon.Recv(&msg) {
		switch msg.Action {
		case "_join": // msg.XID is the player, msg.Value their name
			send(galcon.Message{XID: msg.XID, Action: "/state", Value: "_"})
			send(galcon.Message{XID: msg.XID, Action: "/grid", Value: jsonenc(screen())})
		case "/tap": // the Value of a button the player tapped
			// ...
		}
	}
}
```

Messages the room receives:

- `_join` and `_leave` when a player arrives or goes.
- The `Value` of any grid button with `Name: "action"` the player taps,
  such as `/tap`. A `\` prefix (`\menu`) sends it as `/menu` and closes the
  pause screen.
- `/pause` and `/quit` from the game's own corner buttons.
- Whatever a live embed sends (see Embeds).

Messages the room sends (`XID: 0` sends to everyone in the room):

- `/grid` shows a screen: `jsonenc` of a `grid.Grid`.
- `/state` switches what the game shows: `play` for the Galcon board, `_`
  for screens only. Send one first: nothing shows until a room does.
- `/reset` clears the player's view for a fresh board; `/title` and
  `/caption` set the text at the top of play.
- `/chat` turns chat on or off (`"true"`/`"false"`).
- `/exit` sends the player back to sign-in.

`builtin.vex` lists the rest.

## The Galcon board

The room owns the board, `galcon.Items`: users, planets, and fleets. The game
moves fleets, fights, and grows planets itself, and shows each player the
board from their side. `arcade/arcade.vex` deals a board in `Deal`:

- Add users with `galcon.NewUser()` and give each a `Team`. Team 0 is the
  neutrals: their planets never grow. Put the player's `XID` on their user so
  the game knows which planets are theirs.
- Dress each user: `Meta` is the look of every planet they own, from
  `planets/styles` (`planetstyles.GameEmbed("terrestrial", color)`; see its
  `Catalog`), and `Image` is the ship their fleets fly: `ship-12` is a
  fighter, `ship-32` a jet, and the game's `assets/data/ships` folder holds
  the rest. Without them planets are plain and ships are arrows.
- Add planets with `galcon.Insert(galcon.Item{Type: galcon.TypePlanet, ...})`.
  `galcon.Settle` spreads planets that overlap.
- Launch a fleet by taking ships off a planet and inserting a
  `galcon.TypeFleet` item with a `Source` and `Target` (see `BotMove`).

## Screens

A `grid.Grid` lays out `Items` on a grid of `Cols` by `Rows` cells. Each
`grid.Choice` has a `Type` (`grid.Label`, `grid.Button`, `grid.Input`, ...),
a cell (`X`, `Y`, `Cols`, `Rows`), and text (`Header`, `Body`, `Footer`).
A button sends its `Value` when tapped if its `Name` is `"action"`.
`Quit` is what the top-left button sends. The comments in `grid/grid.vex`
describe every field.

A grid's body keeps a calm 3:2 shape in the middle of the screen. To use
more of a wide screen, set `Expand: true` on the grid, or `Frame: true` on
a cell to place it against the whole screen (Nibbles does: rows 1 to 11 of
the frame, under the title).

A cell can show a planet: `Embed: planetstyles.PreviewEmbed(style, color,
seed, scale)`. Embeds starting `shader:` are drawn by the game itself, so
they need no publishing.

One room can host another: the arcade imports `hello` and, while the player
is in it, passes their messages to `hello.Handle` until it reports they left.

## Embeds

An embed is a VEX package that draws inside a grid cell:
`grid.Choice{Embed: "nibbles"}`. Unlike the room, it runs on the player's
machine, so it is smooth however far away the server is. It has a `main` the
game calls every frame; it draws with `line`, `ztext`, and the other drawing
builtins, and reads input from the `dev` package. Text after `?` in the name
(`"nibbles?game=2"`) reaches it through `getenv`, and a different name starts
a fresh copy.

Players only receive the packages `content.txt` lists, so list every embed and
every package it imports. Keep server-only code, like your rooms, off the list.

**Talking back.** An embed may `send` when its cell is enabled: use
`Type: grid.Custom`, the live cell for a game (a `Button`'s embed can send
too). The game passes what it sends to the room as the player's own message,
as if they had tapped a button with that Value. Only actions starting with
`/` pass, at most 4 a frame and 20 a second. Nibbles does this when a game
ends:

```go
game := getenv("game", "") // from its address, "nibbles?game=3"
send(galcon.Message{Action: "/nibbles-over", Value: game + " " + str(one) + " " + str(two)})
```

and the arcade answers it with a results screen, counting only the report
for the game being played. Embeds in disabled cells, such as a `Label` with
no `Value`, only draw and never send.

**Talking to an embed.** Give its cell a `Name`, and the room can `/tell`
it: `ITEM /action value`. The embed reads `/action value` in its usual
`galcon.Recv` loop on its next run. The arcade tells Nibbles the saved best
score when a game starts:

```go
send(galcon.Message{Action: "/tell", Value: "nibbles /best 120"})
```

and Nibbles shows it above the arena:

```go
var msg galcon.Message
for galcon.Recv(&msg) {
	if msg.Action == "/best" {
		BEST = atoi(msg.Value)
	}
}
```

Any script embed can be told, live or draw-only; messages wait for the
script's next run (up to 64). A draw-only embed can hear but not answer:
what it sends is dropped, so give an embed that replies a live cell. For lasting state, a re-sent grid works too:
a cell whose `Embed` is unchanged keeps running and sees the cell's new
`Value` through `getenv("VALUE")`.

## Saving

Each mod gets a SQLite database, `local.sqlite`, in the folder you opened.
Use `exec`, `queryrow`, and `query` for anything you want to keep; see
`Best` and `SaveBest` in `arcade/arcade.vex`. Files a room writes with
`write` last only while the mod runs.

## Checking and testing

```sh
./vexigo check arcade        # type-check a package
./vexigo test arcade         # run its test* functions (see arcade_test.vex);
                             # their SQL uses local.sqlite in this folder
./vexigo fmt arcade/arcade.vex
```

Errors and `println` output from a running mod go to the game's console
(start it from a terminal to see them). A mod that does not compile will not
open; the sign-in screen shows why.
