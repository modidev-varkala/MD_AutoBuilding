# Changelog

## 1.2.0
- **Two-point start (new default).** Click two corners of one wall; the plugin takes the exact building direction from that wall, snaps the outline's first edge onto it and captures the remaining outline automatically. The roof side of the wall is detected automatically.
- `F` flips to the other side of the wall if the wrong side was taken. `Backspace`/right-click cancels a pending first point, `Esc` cancels it too (a second `Esc` exits the tool).
- Live preview line while picking the second corner.
- New **Capture mode** setting: switch back to the single-click mode any time (Plugins > MD_AutoBuilding > Settings).

## 1.1.0
- **Whole-roof detection.** Roofs are now matched by colour *ratios* (chromaticity) with a brightness window learned from the whole roof, so sunlit and shaded facets (hips, gables, valleys) are captured together. Previously only the single colour patch under the click was selected, giving partial/triangular outlines.
- The roof model is refined over several rounds, so the result no longer depends on which facet you click.
- Narrow, bright roof facets are filled only *inside* the roof, so a similar-coloured driveway next to the house is not captured.
- Building angle is now measured from the full outline (edge-alignment), not from a partial shape. This removes the wrong tilt and stair-stepped edges.
- Outline is regularised in the building frame with rectangular opening/closing, giving clean 90-degree corners and real notches (L/T shapes) kept.
- New **Auto-expand tolerance** option (on by default): steps the tolerance up and keeps the largest result before it leaks onto ground/neighbours.
- Capture window default raised to 800 px and retried automatically with a larger window (up to 1600 px) when the building does not fit.
- Works without SciPy (pure NumPy fallback).

## 1.0.0
- Initial release: click a building to capture a 90-degree outline.
