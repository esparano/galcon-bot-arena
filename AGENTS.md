# Agent Guidelines (`galcon-bot-arena`)

## HTML Previews & Replays
- Always render HTML files (such as 20 Hz replay viewers) live in the browser rather than only sending the raw HTML code or `file://` source links (which open as text in the editor).
- Serve generated HTML files over a local HTTP server (e.g., `python -m http.server`) and open the rendered page in the browser pane so the user sees and can interact with the live preview directly.
