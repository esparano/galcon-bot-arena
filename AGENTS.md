# Agent Guidelines (`galcon-bot-arena`)

## HTML Previews & Replays
- Always render HTML files (such as 20 Hz replay viewers) live in the browser rather than only sending the raw HTML code or `file://` source links (which open as text in the editor).
- Serve generated HTML files over a local HTTP server (e.g., `python -m http.server`) and open the rendered page in the browser pane so the user sees and can interact with the live preview directly.

## Bug Reports & Before/After Replays
- Whenever reporting or investigating a bot gameplay/decision bug, build a concrete **BEFORE** 20 Hz replay scenario first (when feasible) so the user can see the buggy behavior live in action before deciding on a fix.
- Once the fix is implemented, update the replay viewer to show **BEFORE and AFTER side-by-side** (separate tabs in the same multi-tab 20 Hz HTML viewer) alongside unit tests covering the exact scenario.

## Git Workflow (Commit, Merge to Main, Push)
- After every agreed-upon bug fix, feature, or ladder calibration is implemented and verified with passing tests, immediately **commit** the change, **merge to `main`**, and **push to `origin/main`** right away instead of batching multiple fixes uncommitted.
- Never stage or modify `profiles/` or unrelated external working-tree edits (such as active optimizer profile outputs).

## HiveMind Optimization Protocol
- Before tuning, gating, or promoting HiveMind profiles, read `galcon_bot_arena/bots/hivemind/OPTIMIZATION.md` (covers the Pooled Multi-Map Gate in `scripts/hivemind_opt/`, untouched seed ledger, strict 1-send/tick & no-hard-thresholds rules, and `<= 6` total CPU threads cap).
